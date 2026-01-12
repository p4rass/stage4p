import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import re

# ============================================================
# CONFIG
# ============================================================
MODEL_NAME = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ============================================================
# GLOBAL CONSISTENCY DECISION THRESHOLDS
# ============================================================
MIN_CONTRADICT_CLAIMS = 10          # N
MIN_CONTRADICT_CONFIDENCE = 120.0  # T (percentage sum)

# ============================================================
# CONFIG (ULTRA-CONSERVATIVE)
# ============================================================

VERY_STRONG = 0.95     # contradiction almost impossible
STRONG = 0.65          # used for strong evidence accumulation
WEAK = 0.20            # support / neutral very easy

TEMPORAL_CHANGE_THRESHOLD = 0.75
NUMERICAL_THRESHOLD = 0.75
SUPPORT_ACCUMULATION_THRESHOLD = 0.40


LABELS = ["SUPPORT", "NEUTRAL", "CONTRADICT"]

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# MODEL
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

# ============================================================
# SEMANTIC/LOGICAL REASONING MODULE
# ============================================================
def check_semantic_contradiction(claim, passage):
    """
    Check for logical/semantic contradictions that NLI might miss.
    Returns: (is_semantic, contradiction_score, explanation)
    """
    claim_lower = claim.lower()
    passage_lower = passage.lower()
    
    # Weekday logic
    weekdays = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']
    weekend_days = ['saturday', 'sunday']
    
    if 'weekday' in claim_lower or 'weekdays' in claim_lower:
        for day in weekdays:
            if day in passage_lower:
                claim_times = extract_time_mentions(claim)
                passage_times = extract_time_mentions(passage)
                
                if claim_times and passage_times:
                    if claim_times != passage_times:
                        return True, 0.6, f"{day.capitalize()} is a weekday with different info"
        
        for day in weekend_days:
            if day in passage_lower and 'weekend' not in claim_lower:
                return False, 0.0, ""
    
    # Category membership contradictions
    if any(word in claim_lower for word in ['all', 'every', 'always', 'never']):
        if any(word in passage_lower for word in ['some', 'sometimes', 'occasionally']):
            return True, 0.4, "Universal vs existential quantifier mismatch"
    
    # Exclusive categories
    exclusive_pairs = [
        (['dead', 'died', 'deceased'], ['alive', 'living']),
        (['married', 'husband', 'wife'], ['single', 'unmarried', 'divorced']),
        (['open', 'opened', 'opening'], ['closed', 'shut']),
    ]
    
    locations_in_claim = extract_locations(claim_lower)
    locations_in_passage = extract_locations(passage_lower)
    
    if locations_in_claim and locations_in_passage:
        if not any(loc in locations_in_passage for loc in locations_in_claim):
            return False, 0.0, ""
    
    for group1, group2 in exclusive_pairs:
        has_group1_claim = any(word in claim_lower for word in group1)
        has_group2_claim = any(word in claim_lower for word in group2)
        has_group1_passage = any(word in passage_lower for word in group1)
        has_group2_passage = any(word in passage_lower for word in group2)
        
        if (has_group1_claim and has_group2_passage) or (has_group2_claim and has_group1_passage):
            return True, 0.5, "Mutually exclusive categories"
    
    return False, 0.0, ""

def extract_locations(text):
    """Extract potential location mentions (simple heuristic)."""
    locations = [
        'united states', 'us', 'usa', 'america', 'china', 'india', 'japan',
        'europe', 'asia', 'africa', 'canada', 'uk', 'britain', 'france',
        'germany', 'russia', 'brazil', 'mexico', 'australia'
    ]
    found = []
    for loc in locations:
        if loc in text:
            found.append(loc)
    return found

def extract_time_mentions(text):
    """Extract time mentions like '9 AM', '3 PM', '10:00' from text."""
    time_patterns = [
        r'\b(\d{1,2})\s*(?:AM|PM|am|pm)\b',
        r'\b(\d{1,2}):(\d{2})\s*(?:AM|PM|am|pm)?\b',
    ]
    
    times = []
    for pattern in time_patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            times.append(match.group(0).lower())
    
    return times

# ============================================================
# TEMPORAL REASONING MODULE
# ============================================================
def detect_temporal_context(text):
    """
    Detect temporal indicators in text.
    Returns: (temporal_type, temporal_strength)
    """
    text_lower = text.lower()
    
    past_indicators = [
        'was', 'were', 'had', 'did', 'used to', 'previously', 
        'formerly', 'before', 'earlier', 'ago', 'last', 'yesterday',
        'in the past', 'historically'
    ]
    
    change_indicators = [
        'rescheduled', 'changed', 'modified', 'updated', 'revised',
        'cancelled', 'canceled', 'removed', 'deleted', 'withdrew',
        'revoked', 'terminated', 'stopped', 'discontinued',
        'no longer', 'became', 'turned into', 'converted',
        'lost', 'dropped', 'abandoned'
    ]
    
    development_indicators = [
        'developed', 'acquired', 'gained', 'started', 'began',
        'later', 'eventually', 'since then', 'now', 'currently',
        'recently', 'newly'
    ]
    
    present_indicators = [
        'is', 'are', 'currently', 'now', 'presently', 'today',
        'at present', 'these days', 'still'
    ]
    
    temporal_info = {
        'has_past': any(ind in text_lower for ind in past_indicators),
        'has_change': any(ind in text_lower for ind in change_indicators),
        'has_development': any(ind in text_lower for ind in development_indicators),
        'has_present': any(ind in text_lower for ind in present_indicators),
        'change_words': [ind for ind in change_indicators if ind in text_lower],
        'development_words': [ind for ind in development_indicators if ind in text_lower]
    }
    
    return temporal_info

def check_temporal_contradiction(claim, passage):
    """
    Check if passage contradicts claim based on temporal context.
    Returns: (is_temporal, contradiction_score, explanation)
    """
    claim_temporal = detect_temporal_context(claim)
    passage_temporal = detect_temporal_context(passage)
    
    if passage_temporal['has_change']:
        change_strength = len(passage_temporal['change_words']) * 0.3
        
        critical_changes = ['cancelled', 'canceled', 'removed', 'no longer', 
                           'rescheduled', 'revoked', 'terminated', 'lost', 'dropped']
        
        if any(word in passage.lower() for word in critical_changes):
            return True, 0.7, f"State change: {passage_temporal['change_words']}"
        
        return True, min(0.5, change_strength), f"Change detected: {passage_temporal['change_words']}"
    
    if passage_temporal['has_development']:
        if claim_temporal['has_present'] or not claim_temporal['has_past']:
            acquisition_words = ['developed', 'acquired', 'gained', 'became']
            if any(word in passage.lower() for word in acquisition_words):
                return True, -0.2, f"Temporal development (supportive): {passage_temporal['development_words']}"
    
    if claim_temporal['has_present'] and passage_temporal['has_past'] and not passage_temporal['has_present']:
        if 'was' in passage.lower() and 'is' in claim.lower():
            return True, 0.3, "Past vs present tense mismatch"
    
    if ('before' in passage.lower() or 'previously' in passage.lower()) and \
       any(word in claim.lower() for word in ['allergic', 'allergy', 'intolerant', 'sensitive']):
        return True, -0.5, "Past state, medical condition may have developed since then (supportive of change)"
    
    if 'before' in passage.lower() or 'previously' in passage.lower():
        if passage_temporal['has_development'] or 'developed' in passage.lower():
            return True, -0.1, "Past state, possible change over time"
        return True, 0.1, "Past state mentioned"
    
    return False, 0.0, ""

# ============================================================
# NUMERICAL REASONING MODULE
# ============================================================
def extract_numbers(text):
    """Extract all numbers (integers, decimals, percentages) from text."""
    patterns = [
        r'(\d+\.?\d*)\s*%',
        r'\$\s*(\d+\.?\d*)\s*(?:million|billion|thousand|k|m|b)?',
        r'(\d+\.?\d*)',
    ]
    
    numbers = []
    for pattern in patterns:
        matches = re.finditer(pattern, text.lower())
        for match in matches:
            try:
                num = float(match.group(1))
                if 'million' in text[match.start():match.end()+10]:
                    num *= 1_000_000
                elif 'billion' in text[match.start():match.end()+10]:
                    num *= 1_000_000_000
                elif 'thousand' in text[match.start():match.end()+10] or 'k' in text[match.start():match.end()+5]:
                    num *= 1_000
                numbers.append(num)
            except:
                continue
    
    return numbers

def check_numerical_contradiction(claim, passage):
    """
    Check if passage contradicts claim based on numerical values.
    Returns: (is_numerical, contradiction_score)
    """
    claim_numbers = extract_numbers(claim)
    passage_numbers = extract_numbers(passage)
    
    if not claim_numbers:
        return False, 0.0
    
    if not passage_numbers:
        return True, 0.0
    
    # Check for percentage claims
    if '%' in claim:
        claim_pct = [n for n in claim_numbers if n <= 100]
        passage_pct = [n for n in passage_numbers if n <= 100]
        
        if claim_pct and passage_pct:
            claim_val = claim_pct[0]
            passage_val = passage_pct[0]
            
            if 'fail' in passage.lower() or 'not' in passage.lower() or 'ineffective' in passage.lower():
                passage_val = 100 - passage_val
            
            diff = abs(claim_val - passage_val)
            
            if diff <= 5:
                return True, -0.5
            elif diff <= 15:
                return True, 0.3
            else:
                return True, 0.8
    
    # Check for monetary values
    if '$' in claim or 'dollar' in claim.lower():
        claim_money = []
        passage_money = []
        
        for i, num in enumerate(claim_numbers):
            if i < len(claim.split()) and '$' in claim.split()[max(0, i-1):i+2]:
                claim_money.append(num)
        
        for i, num in enumerate(passage_numbers):
            if i < len(passage.split()) and '$' in passage.split()[max(0, i-1):i+2]:
                passage_money.append(num)
        
        if claim_money and passage_money:
            claim_val = max(claim_money)
            passage_val = max(passage_money)
            
            if any(word in claim.lower() for word in ['over', 'more than', 'above', 'at least', 'exceeds']):
                if passage_val < claim_val:
                    ratio = passage_val / claim_val if claim_val > 0 else 0
                    return True, max(0.5, 1.0 - ratio)
                else:
                    return True, -0.3
            
            elif any(word in claim.lower() for word in ['under', 'less than', 'below', 'at most']):
                if passage_val > claim_val:
                    ratio = claim_val / passage_val if passage_val > 0 else 0
                    return True, max(0.5, 1.0 - ratio)
                else:
                    return True, -0.3
            
            else:
                diff_ratio = abs(claim_val - passage_val) / claim_val if claim_val > 0 else 1.0
                if diff_ratio <= 0.05:
                    return True, -0.3
                elif diff_ratio <= 0.15:
                    return True, 0.2
                else:
                    return True, min(0.9, diff_ratio)
    
    if claim_numbers and passage_numbers:
        claim_val = claim_numbers[0]
        passage_val = passage_numbers[0]
        
        if claim_val > 0:
            diff_ratio = abs(claim_val - passage_val) / claim_val
            if diff_ratio > 0.3:
                return True, min(0.6, diff_ratio)
    
    return True, 0.0

# ============================================================
# NLI FOR ONE PASSAGE (ENHANCED)
# ============================================================
def nli_passage_claim(passage: str, claim: str):
    is_semantic, sem_contradiction, sem_explanation = check_semantic_contradiction(claim, passage)
    is_temporal, temp_contradiction, temp_explanation = check_temporal_contradiction(claim, passage)
    is_numerical, num_contradiction = check_numerical_contradiction(claim, passage)
    
    inputs = tokenizer(
        passage,
        claim,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits.squeeze(), dim=0)
    
    base_probs = {
        "support": probs[0].item(),
        "neutral": probs[1].item(),
        "contradict": probs[2].item()
    }
    
    adjustments = []
    adjusted_support = base_probs["support"]
    adjusted_contradict = base_probs["contradict"]
    adjusted_neutral = base_probs["neutral"]
    
    if is_semantic and abs(sem_contradiction) > 0.1:
        if sem_contradiction > 0:
            adjusted_contradict = min(0.99, adjusted_contradict + sem_contradiction)
            adjusted_support = adjusted_support * (1 - sem_contradiction)
            adjustments.append(f"semantic_contra+{sem_contradiction:.2f}")
        else:
            adjusted_support = min(0.99, adjusted_support + abs(sem_contradiction))
            adjusted_contradict = adjusted_contradict * (1 - abs(sem_contradiction))
            adjustments.append(f"semantic_support+{abs(sem_contradiction):.2f}")
    
    if is_temporal and abs(temp_contradiction) > 0.1:
        if temp_contradiction > 0:
            adjusted_contradict = min(0.99, adjusted_contradict + temp_contradiction)
            adjusted_support = adjusted_support * (1 - temp_contradiction)
            adjustments.append(f"temporal_contra+{temp_contradiction:.2f}")
        else:
            adjusted_support = min(0.99, adjusted_support + abs(temp_contradiction))
            adjusted_contradict = adjusted_contradict * (1 - abs(temp_contradiction))
            adjustments.append(f"temporal_support+{abs(temp_contradiction):.2f}")
    
    if is_numerical and abs(num_contradiction) > 0.1:
        if num_contradiction > 0:
            adjusted_contradict = min(0.99, adjusted_contradict + num_contradiction)
            adjusted_support = adjusted_support * (1 - num_contradiction)
            adjustments.append(f"num_contra+{num_contradiction:.2f}")
        else:
            adjusted_support = min(0.99, adjusted_support + abs(num_contradiction))
            adjusted_contradict = adjusted_contradict * (1 - abs(num_contradiction))
            adjustments.append(f"num_support+{abs(num_contradiction):.2f}")
    
    total = adjusted_support + adjusted_contradict + adjusted_neutral
    if total > 0:
        adjusted_support /= total
        adjusted_contradict /= total
        adjusted_neutral /= total
    
    result = {
        "support": max(0.0, adjusted_support),
        "neutral": max(0.0, adjusted_neutral),
        "contradict": max(0.0, adjusted_contradict)
    }
    
    if adjustments:
        result["adjustments"] = " | ".join(adjustments)
    
    return result

# ============================================================
# CONFIDENCE CALIBRATION MODULE
# ============================================================
def calculate_calibrated_confidence(verdict, max_support, max_contradict, 
                                   strong_support_sum, strong_contradict_sum,
                                   num_passages, context):
    """
    Calculate a more meaningful confidence score based on evidence strength and consistency.
    """
    
    if verdict == "INCONSISTENT":
        base_confidence = max_contradict
        
        if strong_contradict_sum > max_contradict:
            agreement_boost = min(0.15, (strong_contradict_sum - max_contradict) / num_passages)
            base_confidence = min(0.99, base_confidence + agreement_boost)
        
        return base_confidence
    
    elif verdict == "CONSISTENT":
        base_confidence = strong_support_sum / num_passages
        
        if max_support > 0.95:
            base_confidence = max(base_confidence, max_support * 0.8)
        
        strong_support_count = sum(1 for _ in range(int(strong_support_sum / 0.5)))
        if strong_support_count >= 2:
            agreement_boost = min(0.2, strong_support_count * 0.08)
            base_confidence = min(0.95, base_confidence + agreement_boost)
        
        if max_contradict > 0.2:
            penalty = max_contradict * 0.3
            base_confidence = max(0.5, base_confidence - penalty)
        
        return base_confidence
    
    else:  # UNCERTAIN
        base_confidence = (max_support + max_contradict) / 2
        
        if max_support > 0.7 and max_contradict > 0.3:
            base_confidence = max(base_confidence, 0.7)
        
        return base_confidence

# ============================================================
# GLOBAL AGGREGATION (IMPROVED WITH EMPTY PASSAGE HANDLING)
# ============================================================
def verify_claim_global(claim: str, passages: list):
    # Handle empty passages
    if not passages or len(passages) == 0:
        return {
            "claim": claim,
            "verdict": "NO_EVIDENCE",
            "confidence": 0.0,
            "max_support": 0.0,
            "max_contradict": 0.0,
            "strong_support_sum": 0.0,
            "strong_contradict_sum": 0.0,
            "evidence": [],
            "context": {
                "temporal_changes": False,
                "numerical_reasoning": False,
                "semantic_reasoning": False,
                "threshold_used": STRONG
            }
        }
    
    evidence = []
    support_scores = []
    contradict_scores = []
    
    has_temporal_changes = False
    has_numerical_reasoning = False
    has_semantic_reasoning = False
    temporal_contradiction_count = 0
    numerical_contradiction_count = 0

    for passage in passages:
        probs = nli_passage_claim(passage, claim)
        evidence.append({"passage": passage, "probs": probs})
        support_scores.append(probs["support"])
        contradict_scores.append(probs["contradict"])
        
        if 'adjustments' in probs:
            if 'temporal_contra' in probs['adjustments']:
                has_temporal_changes = True
                temporal_contradiction_count += 1
            if 'num_contra' in probs['adjustments']:
                has_numerical_reasoning = True
                numerical_contradiction_count += 1
            if 'semantic_contra' in probs['adjustments']:
                has_semantic_reasoning = True

    max_support = max(support_scores) if support_scores else 0.0
    max_contradict = max(contradict_scores) if contradict_scores else 0.0

    strong_threshold = STRONG
    if has_temporal_changes:
        strong_threshold = TEMPORAL_CHANGE_THRESHOLD
    elif has_numerical_reasoning:
        strong_threshold = NUMERICAL_THRESHOLD
    
    strong_support_sum = sum(s for s in support_scores if s >= strong_threshold)
    strong_contradict_sum = sum(c for c in contradict_scores if c >= strong_threshold)
    
    meaningful_contradictions = sum(1 for c in contradict_scores if c >= strong_threshold)
    meaningful_supports = sum(1 for s in support_scores if s >= strong_threshold)

    # Decision logic
    if max_contradict >= VERY_STRONG:
        verdict = "INCONSISTENT"
        confidence = max_contradict
    elif has_temporal_changes and max_contradict >= TEMPORAL_CHANGE_THRESHOLD:
        verdict = "INCONSISTENT"
        confidence = max_contradict
    elif strong_contradict_sum >= 1.2:
        verdict = "INCONSISTENT"
        confidence = strong_contradict_sum / len(passages)
    elif max_contradict < strong_threshold and strong_support_sum >= SUPPORT_ACCUMULATION_THRESHOLD:
        verdict = "CONSISTENT"
        confidence = strong_support_sum / len(passages)
    elif meaningful_supports >= 2 and strong_support_sum >= 1.5 and strong_support_sum > strong_contradict_sum * 2:
        verdict = "CONSISTENT"
        confidence = strong_support_sum / len(passages)
    else:
        verdict = "UNCERTAIN"
        confidence = max(max_support, max_contradict)
    
    calibrated_confidence = calculate_calibrated_confidence(
        verdict, max_support, max_contradict,
        strong_support_sum, strong_contradict_sum,
        len(passages), {
            "temporal_changes": has_temporal_changes,
            "numerical_reasoning": has_numerical_reasoning,
            "semantic_reasoning": has_semantic_reasoning
        }
    )

    return {
        "claim": claim,
        "verdict": verdict,
        "confidence": round(calibrated_confidence * 100, 2),
        "max_support": round(max_support, 3),
        "max_contradict": round(max_contradict, 3),
        "strong_support_sum": round(strong_support_sum, 3),
        "strong_contradict_sum": round(strong_contradict_sum, 3),
        "evidence": evidence,
        "context": {
            "temporal_changes": has_temporal_changes,
            "numerical_reasoning": has_numerical_reasoning,
            "semantic_reasoning": has_semantic_reasoning,
            "threshold_used": strong_threshold
        }
    }

# ============================================================
# LOAD TEST CASES FROM FILE
# ============================================================
def load_test_cases(filename):
    """
    Load test cases from JSON file.
    Expected format: [{"claim": "...", "passages": ["...", "..."]}, ...]
    """
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

# ============================================================
# MAIN EXECUTION
if __name__ == "__main__":
    INPUT_FILE = "task3sheet.json"
    REPORT_FILE = "final_report.json"

    try:
        global_tests = load_test_cases(INPUT_FILE)

        total_claims = 0

        verdict_counts = {
            "CONSISTENT": 0,
            "INCONSISTENT": 0,
            "UNCERTAIN": 0,
            "NO_EVIDENCE": 0
        }

        cumulative_confidence = {
            "CONSISTENT": 0.0,
            "INCONSISTENT": 0.0,
            "UNCERTAIN": 0.0
        }

        for test in global_tests:
            result = verify_claim_global(test["claim"], test["passages"])

            total_claims += 1
            verdict = result["verdict"]

            verdict_counts[verdict] += 1

            if verdict in cumulative_confidence:
                cumulative_confidence[verdict] += result["confidence"]

        # ====================================================
        # FINAL 0 / 1 CONSISTENCY DECISION
        # ====================================================
        inconsistent_claims = verdict_counts["INCONSISTENT"]
        inconsistent_confidence = cumulative_confidence["INCONSISTENT"]

        if (inconsistent_claims >= MIN_CONTRADICT_CLAIMS and
            inconsistent_confidence >= MIN_CONTRADICT_CONFIDENCE):
            final_consistency = 0
        else:
            final_consistency = 1

        # ====================================================
        # TERMINAL OUTPUT
        # ====================================================
        print("\n========== FINAL SUMMARY ==========")
        print("TOTAL CLAIMS:", total_claims)
        print("\nCUMULATIVE CONFIDENCE:")
        print(" SUPPORT     :", round(cumulative_confidence["CONSISTENT"], 2))
        print(" CONTRADICT  :", round(cumulative_confidence["INCONSISTENT"], 2))
        print(" NEUTRAL     :", round(cumulative_confidence["UNCERTAIN"], 2))

        print("\nFINAL CONSISTENCY FLAG:", final_consistency)
        print("===================================\n")
        summary_lines = []
        summary_lines.append("========== FINAL SUMMARY ==========")
        summary_lines.append(f"TOTAL CLAIMS: {total_claims}")
        summary_lines.append("")
        summary_lines.append("CUMULATIVE CONFIDENCE:")
        summary_lines.append(f" SUPPORT     : {round(cumulative_confidence['CONSISTENT'], 2)}")
        summary_lines.append(f" CONTRADICT  : {round(cumulative_confidence['INCONSISTENT'], 2)}")
        summary_lines.append(f" NEUTRAL     : {round(cumulative_confidence['UNCERTAIN'], 2)}")
        summary_lines.append("")
        summary_lines.append(f"FINAL CONSISTENCY FLAG: {final_consistency}")
        summary_lines.append("===================================")

        final_summary_text = "\n".join(summary_lines)

        # ====================================================
        # REPORT FILE (NO CLAIM DETAILS)
        # ====================================================
        final_report = {
            "total_claims": total_claims,
            "verdict_counts": verdict_counts,
            "cumulative_confidence": {
                "support": round(cumulative_confidence["CONSISTENT"], 2),
                "contradict": round(cumulative_confidence["INCONSISTENT"], 2),
                "neutral": round(cumulative_confidence["UNCERTAIN"], 2)
            },
            "final_consistency_flag": final_consistency,
            "decision_rule": {
                "min_contradict_claims": MIN_CONTRADICT_CLAIMS,
                "min_contradict_confidence": MIN_CONTRADICT_CONFIDENCE
            }
        }

        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=4)

        print(f"Final report written to '{REPORT_FILE}'")

    except Exception as e:
        print("ERROR:", str(e))

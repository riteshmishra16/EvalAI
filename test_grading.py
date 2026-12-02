import sys
sys.path.insert(0, r'C:\Users\rites\OneDrive\Desktop\EvalAI')
from src.predict import evaluate_answer

q   = "What is Gradient Descent and what is its role in model training?"
ref = "Gradient Descent is an iterative optimization algorithm used to minimize a loss function by updating model weights in the opposite direction of the gradient."

tests = [
    # Context-awareness tests
    ("WRONG context: 'does NOT minimize loss function'",
     "Gradient descent does not minimize the loss function; it actually maximizes the reward."),

    ("WRONG context: 'maximizes the loss function'",
     "Gradient descent maximizes the loss function by updating model weights."),

    ("CORRECT context: 'minimizes loss function'",
     "Gradient descent minimizes the loss function by updating model weights iteratively."),

    ("CORRECT - 'cost function' synonym for loss function",
     "Gradient descent minimizes the cost function by iteratively updating weights in the opposite direction of the gradient."),

    ("NEGATED concept: 'weights are not updated'",
     "In gradient descent, model weights are not updated, the bias terms are adjusted instead."),

    ("CORRECT full answer",
     "Gradient Descent is an iterative optimization algorithm used to minimize a loss function by updating model weights in the opposite direction of the gradient."),
]

print("=" * 72)
print(f"{'TEST':<48} {'SCORE':>6}  MATCHED")
print("=" * 72)
for label, s in tests:
    res = evaluate_answer(s, ref, question=q, max_score=10.0)
    score   = res['total_marks']
    matched = res['matched_concepts']
    errors  = res['errors_detected']
    err_flag = " ⚠ CONTRADICTION" if errors and "None" not in str(errors[0]) and "off-topic" not in str(errors[0]) else ""
    print(f"{label:<48} {score:>5}/10  {matched}{err_flag}")
print("=" * 72)

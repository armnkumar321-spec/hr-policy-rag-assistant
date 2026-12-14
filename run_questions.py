import json
from rag import answer

QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]

if __name__ == "__main__":
    results = []
    for i, q in enumerate(QUESTIONS, 1):
        r = answer(q)
        results.append({"q": f"Q{i}", "question": q, **r})
        print(f"\nQ{i}. {q}\n  Answer : {r['answer']}\n  Sources: {r['sources']}")
    with open("outputs.json", "w") as f:
        json.dump(results, f, indent=2)

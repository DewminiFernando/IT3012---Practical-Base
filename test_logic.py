from logic_engine import KnowledgeBase


def test_forward_chaining():
    kb = KnowledgeBase()

    # Add domain rules
    kb.tell_rule(
        ["TargetVisible", "HasDust"],
        "SafeToEngage"
    )

    kb.tell_rule(
        ["SafeToEngage", "BloodseekerMissing"],
        "Retreat"
    )

    # ==================================================
    # TEST CASE 1 — SAFE ENGAGEMENT
    # ==================================================
    kb.clear_facts()
    kb.tell_fact("TargetVisible")
    kb.tell_fact("HasDust")
    kb.forward_chain()

    assert "SafeToEngage" in kb.facts, (
        "Test 1 Failed: Should deduce SafeToEngage"
    )
    assert "Retreat" not in kb.facts, (
        "Test 1 Failed: Should NOT deduce Retreat"
    )

    # ==================================================
    # TEST CASE 2 — RETREAT
    # ==================================================
    kb.clear_facts()
    kb.tell_fact("TargetVisible")
    kb.tell_fact("HasDust")
    kb.tell_fact("BloodseekerMissing")
    kb.forward_chain()

    assert "SafeToEngage" in kb.facts, (
        "Test 2 Failed: Should deduce SafeToEngage"
    )
    assert "Retreat" in kb.facts, (
        "Test 2 Failed: Should deduce Retreat"
    )

    # ==================================================
    # TEST CASE 3 — MISSING PREMISE
    # ==================================================
    kb.clear_facts()
    kb.tell_fact("TargetVisible")
    kb.tell_fact("BloodseekerMissing")
    kb.forward_chain()

    assert "SafeToEngage" not in kb.facts, (
        "Test 3 Failed: HasDust is missing"
    )
    assert "Retreat" not in kb.facts, (
        "Test 3 Failed: Retreat must not be inferred"
    )

    print("All Logic Engine Test Cases Passed!")


if __name__ == "__main__":
    test_forward_chaining()

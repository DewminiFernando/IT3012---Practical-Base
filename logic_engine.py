"""
logic_engine.py
---------------
Step 1.1 – Knowledge Base (KB) implementation.

Provides the KnowledgeBase class which stores propositional facts and
IF-THEN rules.  Forward chaining (Step 2.1) will be added separately.
"""

from __future__ import annotations
from typing import List, Tuple


class KnowledgeBase:
    """A simple propositional knowledge base.

    Attributes
    ----------
    facts : set[str]
        The set of currently known fact strings.  A set is used so that
        the same fact is never stored more than once.
    rules : list[tuple[list[str], str]]
        A list of logical rules.  Each rule is stored as a two-element
        tuple ``(premise_list, conclusion_string)`` where *premise_list*
        is a list of fact strings that must all be true for the rule to
        fire and *conclusion_string* is the fact that becomes true when
        the rule fires.
    """

    def __init__(self) -> None:
        """Initialise an empty knowledge base.

        Both *facts* and *rules* start empty so the KB is ready to
        accept assertions and rule definitions immediately after creation.
        """
        self.facts: set[str] = set()
        self.rules: List[Tuple[List[str], str]] = []

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def tell_fact(self, fact_string: str) -> None:
        """Assert a single fact into the knowledge base.

        Parameters
        ----------
        fact_string : str
            A propositional fact expressed as a plain string, e.g.
            ``"is_mammal(dog)"``.

        Because *facts* is a ``set``, calling this method with the same
        string multiple times has no additional effect – duplicates are
        silently ignored.
        """
        self.facts.add(fact_string)

    def tell_rule(self, premise_list: List[str], conclusion_string: str) -> None:
        """Add an IF-THEN rule to the knowledge base.

        Parameters
        ----------
        premise_list : list[str]
            A list of fact strings that together form the antecedent (the
            IF part) of the rule.  All premises must be present in *facts*
            for the rule to fire during forward chaining.
        conclusion_string : str
            The fact string that represents the consequent (the THEN part)
            of the rule – what becomes known when all premises are true.

        The rule is stored as the tuple ``(premise_list, conclusion_string)``
        and appended to *rules*.
        """
        rule: Tuple[List[str], str] = (premise_list, conclusion_string)
        self.rules.append(rule)

    def clear_facts(self) -> None:
        """Remove all facts from the knowledge base.

        Only the *facts* set is cleared; the *rules* list is left
        completely intact so that the same ruleset can be reused with a
        fresh set of assertions.
        """
        self.facts.clear()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def forward_chain(self) -> set:
        """Run the forward-chaining inference algorithm.

        Repeatedly scans every rule in ``self.rules``.  Whenever all
        premises of a rule are already in ``self.facts`` and the
        conclusion is not yet known, the conclusion is added to
        ``self.facts`` and another pass is performed.  The loop
        terminates when a complete pass over every rule adds no new fact
        (fixed point).

        ``self.facts`` is updated in place.

        Returns
        -------
        set[str]
            A copy of the final facts set after all possible inferences
            have been drawn (convenient for testing without mutating the
            return value).
        """
        new_facts_added = True

        while new_facts_added:
            new_facts_added = False                   # reset at start of each pass

            for premises, conclusion in self.rules:
                if all(premise in self.facts for premise in premises):
                    if conclusion not in self.facts:
                        self.facts.add(conclusion)
                        new_facts_added = True        # trigger another pass

        return set(self.facts)                        # return a copy, not the live set

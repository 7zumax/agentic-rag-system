"""Offline test of the agent loop. A scripted FakeLLM replaces the real model so we can check
every branch without an API key:  python -m tests.test_agent_offline"""
import json

from src.agent import AgenticRAG
from src.retriever import HybridRetriever


class FakeLLM:
    """Returns canned replies depending on which agent stage is calling (detected from the system prompt)."""
    def __init__(self, plan, evidence_ok=True, eval_ok=True, planner_breaks=False):
        self.plan, self.evidence_ok, self.eval_ok, self.planner_breaks = plan, evidence_ok, eval_ok, planner_breaks
        self.calls = []

    def chat(self, system, user, max_tokens=0):
        self.calls.append(system[:40])
        if "reviewer found problems" in user:
            return "REFINED answer [PY101/syllabus.pdf | page 2]"
        return "Draft answer [PY101/syllabus.pdf | page 2]"

    def chat_json(self, system, user, max_tokens=0):
        self.calls.append(system[:40])
        if "planner" in system:
            if self.planner_breaks:
                raise ValueError("bad json")
            return self.plan
        if "judge whether retrieved evidence" in system:
            if self.evidence_ok:
                return {"sufficient": True, "missing": "", "new_steps": []}
            return {"sufficient": False, "missing": "evaluator role",
                    "new_steps": [{"tool": "search_documents", "args": {"query": "PY101 late work penalty per day"}}]}
        if "evaluator" in system:
            return {"faithful": self.eval_ok, "complete": True, "has_citations": True, "score": 5 if self.eval_ok else 2,
                    "problems": "" if self.eval_ok else "claim X unsupported", "suggested_searches": []}
        raise AssertionError(system)


def main():
    r = HybridRetriever()
    steps_of = lambda out: [t["step"] for t in out["trace"]]

    # 1) multi-step plan: search + data analysis + calculator, evidence OK, evaluation OK
    plan = {"intent": "compare", "needs_retrieval": True, "steps": [
        {"tool": "search_documents", "args": {"query": "PY101 late submission policy"}},
        {"tool": "analyze_data", "args": {"table": "PY101/schedule.csv",
                                          "pandas_expression": "len(df)"}},
        {"tool": "calculator", "args": {"expression": "0.3*72 + 0.4*85 + 0.3*90"}}]}
    out = AgenticRAG(r, FakeLLM(plan)).run("multi-part question")
    print("1 multi-step       :", steps_of(out))
    assert [t["tool"] for t in out["trace"] if t["step"] == "tool_call"] == ["search_documents", "analyze_data", "calculator"]
    assert out["trace"][2]["output_preview"] == "12" and "82.6" in out["trace"][3]["output_preview"]

    # 2) weak evidence -> query refinement round
    out = AgenticRAG(r, FakeLLM({"needs_retrieval": True, "steps": [
        {"tool": "search_documents", "args": {"query": "x"}}]}, evidence_ok=False)).run("q")
    print("2 query refinement :", steps_of(out))
    assert steps_of(out).count("tool_call") == 2 and "check_evidence" in steps_of(out)

    # 3) evaluator rejects draft -> refine
    out = AgenticRAG(r, FakeLLM({"needs_retrieval": True, "steps": [
        {"tool": "search_documents", "args": {"query": "x"}}]}, eval_ok=False)).run("q")
    print("3 refine           :", steps_of(out), "->", out["answer"])
    assert out["answer"].startswith("REFINED")

    # 4) chit-chat -> no retrieval
    out = AgenticRAG(r, FakeLLM({"needs_retrieval": False, "steps": []})).run("hi")
    print("4 no retrieval     :", steps_of(out))
    assert steps_of(out) == ["analyze_and_plan", "direct_answer"]

    # 5) tool budget: 10 planned calls, max 3 allowed
    many = [{"tool": "calculator", "args": {"expression": "1+1"}}] * 10
    out = AgenticRAG(r, FakeLLM({"needs_retrieval": True, "steps": many}), max_tool_calls=3).run("q")
    print("5 budget stop      :", steps_of(out))
    assert steps_of(out).count("tool_call") == 3 and "budget_stop" in steps_of(out)

    # 6) planner returns broken JSON -> safe fallback search
    out = AgenticRAG(r, FakeLLM({}, planner_breaks=True)).run("what is the ML301 late penalty")
    print("6 planner fallback :", steps_of(out), "| sources:", [s["label"] for s in out["sources"]][:2])
    assert out["sources"]

    print("\nALL OFFLINE AGENT TESTS PASSED")


if __name__ == "__main__":
    main()

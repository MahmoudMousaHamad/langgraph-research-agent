# LangGraph Self-Correcting Research Agent

A multi-node agentic workflow built with **LangGraph** that autonomously researches a topic, drafts a report, and self-critiques in a loop until the output meets a quality threshold.

## What It Does

Given a research topic, the agent:

1. Searches the live web for relevant information (via Tavily)
2. Synthesizes findings into a structured 2-paragraph report
3. Critiques its own draft and, if quality is insufficient, feeds targeted feedback back into a new search round
4. Repeats until the grader issues a `CLEAR` verdict or a revision cap (3) is reached

## Architecture

```
[researcher] ──► [writer] ──► [grader]
     ▲                            │
     │     critique (loop)        │ CLEAR / max revisions
     └────────────────────────────┘
                                  │
                                 END
```

### State (`AgentState`)

| Field            | Type  | Purpose                      |
| ---------------- | ----- | ---------------------------- |
| `target_topic`   | `str` | The research question        |
| `research_notes` | `str` | Raw content from web search  |
| `draft`          | `str` | Current report draft         |
| `critique`       | `str` | Grader feedback or `"CLEAR"` |
| `revision_count` | `int` | Loop guard (max 3)           |

### Nodes

| Node         | Role                                                                                                |
| ------------ | --------------------------------------------------------------------------------------------------- |
| `researcher` | Calls Tavily search. If a critique exists, it narrows the query using the grader's feedback.        |
| `writer`     | Prompts GPT-4o-mini to synthesize research notes into a report, incorporating any prior critique.   |
| `grader`     | Evaluates the draft. Responds with `"CLEAR"` if sufficient, or a 1-sentence corrective instruction. |

### Conditional Edge

```python
def should_continue(state) -> Literal["continue", "end"]:
    if "CLEAR" in state["critique"] or state["revision_count"] >= 3:
        return "end"
    return "continue"
```

The graph loops `grader → researcher` on failure and terminates on success or after 3 revisions — preventing infinite loops while allowing meaningful self-correction.

## Key LangGraph Concepts Demonstrated

- **`StateGraph` with `TypedDict` state** — typed, persistent state passed between nodes
- **Conditional edges** — dynamic routing based on runtime state values
- **Cycles / feedback loops** — the graph is not a DAG; it revisits nodes based on critique
- **Compiled graph** — `app = workflow.compile()` produces a runnable with `.invoke()` and `.get_graph()`

## Stack

- `langgraph` — graph orchestration
- `langchain-openai` — LLM (GPT-4o-mini)
- `langchain-community` / `tavily-python` — web search tool

## Usage

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...
export TAVILY_API_KEY=...
python agent.py
```

Output: a final report printed to stdout + `graph_image.png` (Mermaid diagram of the compiled graph).

## Example Output

```
--- Starting Agentic Workflow ---

--- FINAL REPORT ---
<2-paragraph synthesis on the topic>

Total Revisions: 2
```

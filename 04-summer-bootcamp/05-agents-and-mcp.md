# Agents and MCP

## AI agents = LLM + harness

On its own an LLM just turns text into text. The **harness** is the software
wrapped around it that turns it into an **agent**: it can call tools, keep
memory, loop, and carry out multi-step tasks.

Three words that get mixed up:
- **Workflow:** *you* hard-code the steps, and the LLM fills in a few of them.
- **AI agent:** the LLM *decides* the steps itself, choosing which tool to call
  next (a ReAct-style loop of think → act → observe).
- **Agentic AI:** systems built from one or many such agents working towards
  bigger goals with more autonomy.

## RAG, the simplest useful pattern

```
query ──► search a vector DB for relevant chunks ──► LLM reads query + chunks ──► answer
```

Retrieval-Augmented Generation gives the model facts it wasn't trained on.
(This is the setting of my [research project](../03-linguafranca-hop-probes/),
which is about what happens when retrieval misses the paragraph a reasoning
step needs.)

## MCP (Model Context Protocol)

An open standard for connecting LLMs to **external tools and data**: files,
databases, Slack, Gmail, docs. Think of it as **USB-C for AI**: one standard
plug instead of a custom integration for every tool. An MCP server exposes
tools; the model calls them as functions and the results come back into its
context window.

## Frameworks vs runtimes

- **Framework:** the building blocks for making agents, e.g. **LangChain**,
  **CrewAI**, Google **ADK**.
- **Runtime:** the engine that actually runs the agent's control flow, e.g.
  **LangGraph**.

**LangGraph** has 3 core pieces, a bit like a C struct plus a graph:
- **State:** the shared data passed around
- **Nodes:** functions or steps that read and update the state
- **Edges:** which node runs next (they can be conditional, so loops are easy)

**Which to pick:**
- LangChain: quick chains and tons of integrations
- LangGraph: when you need real control (loops, branching, state, retries)
- CrewAI: **multi-agent systems (MAS)**, with agents given roles that collaborate
- ADK: Google's agent kit, if you're in that ecosystem

Practical tip from the seniors: if you're using LangChain or LangGraph, set up
the **LangChain docs MCP server** in VS Code so your coding assistant reads the
real docs, or at least look up the component first (e.g. the "models"
component) before writing code.

## HITL (Human in the Loop)

Keep a human in the process to review, correct, approve or label, for accuracy,
safety and less bias. In agents this usually means pausing for approval before
risky actions.

## MOYA

**MOYA (Meta Orchestration framework for Your Agents)** is an open-source
multi-agent framework from MontyCloud, built for using GenAI in real cloud
operations (CloudOps), where many specialized agents need to be orchestrated
together.

## The task we got

Look at the "gold standard" **web research agent** examples in LangChain or
LangGraph (and the others), pick one, understand how it works, make a
**Tavily** account (a search API made for agents), and build it.

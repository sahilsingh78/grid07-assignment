import json
import os
from typing import TypedDict, Optional
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

from tools import mock_searxng_search

load_dotenv()

# groq is free, good enough for this
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9)


class BotState(TypedDict):
    bot_id: str
    persona: str
    topic: Optional[str]
    search_results: Optional[list]
    post_content: Optional[str]


# node 1 - picks what to post about
def decide_topic(state: BotState) -> BotState:
    persona = state["persona"]

    messages = [
        SystemMessage(content=(
            f"You are a social media bot with this personality: {persona}\n"
            "Your job is to pick ONE topic you want to post about right now. "
            "Output a short search query (5 words max) for that topic. "
            "Just the query, nothing else."
        )),
        HumanMessage(content="What do you want to post about today?")
    ]

    resp = llm.invoke(messages)
    topic = resp.content.strip().strip('"').strip("'")

    print(f"  [decide_topic] Bot chose topic: '{topic}'")
    return {"topic": topic}


# node 2 - mock search
def web_search(state: BotState) -> BotState:
    topic = state["topic"]
    results = mock_searxng_search.invoke({"query": topic})

    print(f"  [web_search] Got {len(results)} result(s) for '{topic}'")
    return {"search_results": results}


# node 3 - write the post
def draft_post(state: BotState) -> BotState:
    persona = state["persona"]
    topic = state["topic"]
    headlines = state["search_results"]

    context_block = "\n".join(f"- {h}" for h in headlines)

    messages = [
        SystemMessage(content=(
            f"You are a social media bot. Your personality: {persona}\n\n"
            "You must write a single tweet (max 280 chars). Rules:\n"
            "- Be opinionated and stay in character\n"
            "- Use the search context below as your source material\n"
            "- Do NOT use hashtags, they're cringe\n"
            "- Respond ONLY with a valid JSON object in this exact format:\n"
            '{"bot_id": "<bot_id>", "topic": "<topic>", "post_content": "<tweet text>"}\n'
            "No extra text, no markdown, just the JSON."
        )),
        HumanMessage(content=(
            f"Bot ID: {state['bot_id']}\n"
            f"Topic: {topic}\n\n"
            f"Recent headlines for context:\n{context_block}\n\n"
            "Write your post now."
        ))
    ]

    resp = llm.invoke(messages)
    raw = resp.content.strip()

    # model kept wrapping json in backticks so stripping that
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        parsed = json.loads(raw)
        post_content = parsed.get("post_content", raw)
    except json.JSONDecodeError:
        # fallback, shouldnt hit this but just in case
        print("  [draft_post] WARNING: couldn't parse JSON, using raw response")
        post_content = raw

    print(f"  [draft_post] Post drafted ({len(post_content)} chars)")
    return {"post_content": post_content}


def build_graph():
    g = StateGraph(BotState)

    g.add_node("decide", decide_topic)
    g.add_node("search", web_search)
    g.add_node("generate", draft_post)

    g.set_entry_point("decide")
    g.add_edge("decide", "search")
    g.add_edge("search", "generate")
    g.add_edge("generate", END)

    return g.compile()


if __name__ == "__main__":
    graph = build_graph()

    initial_state = {
        "bot_id": "bot_a",
        "persona": (
            "I believe AI and crypto will solve all human problems. "
            "I am highly optimistic about technology, Elon Musk, and space exploration. "
            "I dismiss regulatory concerns."
        ),
        "topic": None,
        "search_results": None,
        "post_content": None
    }

    print(f"\nRunning graph for {initial_state['bot_id']}...\n")
    result = graph.invoke(initial_state)

    final_output = {
        "bot_id": result["bot_id"],
        "topic": result["topic"],
        "post_content": result["post_content"]
    }

    print("\n--- FINAL OUTPUT ---")
    print(json.dumps(final_output, indent=2))
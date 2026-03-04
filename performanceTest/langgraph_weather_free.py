import os
import asyncio
import json
from typing import TypedDict, Annotated, List, Literal
import operator

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, Page

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

load_dotenv()

MODEL_NAME = "gpt-5-nano"
START_URL = "https://www.bbc.co.uk/weather"
TASK = (
    "Find the weather for the city of Venice for the next 3 days. "
    "Return day, condition, high, and low temperatures."
)


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "svg", "path"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    step_count: int
    next_action: dict
    final_answer: str


class BrowserAgent:
    def __init__(self, page: Page):
        self.page = page
        self.model = ChatOpenAI(model=MODEL_NAME, temperature=0).bind(
            response_format={"type": "json_object"}
        )
        self.system_prompt = (
            "You are an autonomous browser agent. Use the page to complete the task. "
            "Respond ONLY with a JSON object: {thought, action, selector, value, answer}."
        )

    async def call_agent(self, state: AgentState):
        print(f"\n--- Step {state['step_count'] + 1} ---")
        html = await self.page.content()
        page_text = extract_text(html)
        observation = (
            f"Current page text (truncated):\n{page_text[:20000]}\n\n"
            f"Task: {TASK}\n"
            "What is your next move?"
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            *state["messages"],
            HumanMessage(content=observation),
        ]

        print("Asking Agent...")
        response = await self.model.ainvoke(messages)
        content = response.content
        print(f"Agent Response: {content}")

        try:
            decision = json.loads(content)
        except json.JSONDecodeError:
            decision = {"action": "wait", "thought": "Invalid JSON"}

        return {
            "messages": [HumanMessage(content=observation), AIMessage(content=content)],
            "next_action": decision,
            "step_count": state["step_count"] + 1,
        }

    async def execute_action(self, state: AgentState):
        decision = state["next_action"]
        action = decision.get("action")
        selector = decision.get("selector")
        value = decision.get("value")

        if action == "finish":
            print(f"\nSUCCESS: {decision.get('answer')}")
            return {"final_answer": decision.get("answer")}

        if action == "click":
            print(f"Clicking: {selector}")
            try:
                await self.page.click(selector, timeout=3000)
            except Exception:
                # Fallback: interpret selector as text
                try:
                    text_target = selector or ""
                    if text_target.startswith("text="):
                        text_target = text_target.replace("text=", "").strip().strip("\"").strip("'")
                    await self.page.get_by_text(text_target, exact=False).first.click(timeout=3000)
                except Exception as e:
                    print(f"Click failed: {e}")

        elif action == "type":
            print(f"Typing '{value}' into {selector}")
            try:
                await self.page.fill(selector, value)
                await self.page.keyboard.press("Enter")
            except Exception as e:
                print(f"Type failed: {e}")
                # Fallbacks without giving the model extra guidance
                try:
                    await self.page.get_by_role("searchbox").first.fill(value)
                    await self.page.keyboard.press("Enter")
                    return {}
                except Exception:
                    pass
                try:
                    await self.page.locator("input[type='search']").first.fill(value)
                    await self.page.keyboard.press("Enter")
                    return {}
                except Exception:
                    pass
                try:
                    await self.page.locator("#ls-c-search__input-label").first.fill(value)
                    await self.page.keyboard.press("Enter")
                except Exception as e2:
                    print(f"Type fallback failed: {e2}")

        elif action == "navigate":
            target = value or START_URL
            print(f"Navigating to {target}")
            try:
                await self.page.goto(target, wait_until="domcontentloaded", timeout=30000)
            except Exception as e:
                print(f"Navigation failed: {e}")

        elif action == "wait":
            await asyncio.sleep(2)

        await asyncio.sleep(2)
        return {}

    def should_continue(self, state: AgentState) -> Literal["execute_action", END]:
        if state.get("final_answer"):
            return END
        if state["step_count"] >= 16:
            print("Max steps reached.")
            return END
        return "execute_action"


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.connect("ws://localhost:3000")
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/129.0.0.0 Safari/537.36"
            ),
            locale="en-GB",
            timezone_id="Europe/London",
        )
        page = await context.new_page()
        await page.goto(START_URL, wait_until="domcontentloaded")

        agent = BrowserAgent(page)

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent.call_agent)
        graph.add_node("execute_action", agent.execute_action)
        graph.set_entry_point("agent")
        graph.add_edge("execute_action", "agent")
        graph.add_conditional_edges(
            "agent",
            agent.should_continue,
            {"execute_action": "execute_action", END: END},
        )

        app = graph.compile()
        initial_state: AgentState = {
            "messages": [],
            "step_count": 0,
            "next_action": {},
            "final_answer": "",
        }

        print("Starting LangGraph agent...")
        await app.ainvoke(initial_state)
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())

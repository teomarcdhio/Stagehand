import os
import asyncio
import json
from typing import TypedDict, Annotated, List, Literal
import operator

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, Page
# Removed broken playwright_stealth import

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# Configuration
MODEL_NAME = "gpt-5-nano"
URL = "https://www.bbc.co.uk/weather"
INSTRUCTION = (
    "On BBC Weather, search for Venice, Italy. Then extract the next 3 days of "
    "forecast for Venice. Include day name, condition, high, and low temperatures. The search box is called 'Enter a town, city or UK postcode'. Complete the task in as few steps as possible."
)
GOAL = INSTRUCTION
STRICT_ACTIONS = True

# --- Helper Functions ---

async def get_page_content(page: Page) -> str:
    """Gets the simplified text content of the page to save tokens."""
    content = await page.content()
    soup = BeautifulSoup(content, 'html.parser')
    
    # Remove script and style elements
    for script in soup(["script", "style", "svg", "path"]):
        script.decompose()
        
    # Get text
    text = soup.get_text(separator=' ', strip=True)
    
    # Break into lines and remove leading/trailing space on each
    lines = (line.strip() for line in text.splitlines())
    # Break multi-headlines into a line each
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    # Drop blank lines
    text = '\n'.join(chunk for chunk in chunks if chunk)
    
    # Simple truncation to avoid token limits
    return text[:20000]

# --- State Definition ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    step_count: int
    next_action: dict  # To pass the parsed action from agent to tool
    final_answer: str
    token_log: Annotated[List[dict], operator.add]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int

# --- Graph Nodes ---

class BrowserAgent:
    def __init__(self, page: Page):
        self.page = page
        self.model = ChatOpenAI(model=MODEL_NAME, temperature=0).bind(
            response_format={"type": "json_object"}
        )
        self.system_prompt = """You are an autonomous browser agent.
You are interacting with a web page via Playwright.
Your goal is to accomplish the user's task with as few steps as possible.

You will receive the text content of the current page.
You must output a JSON object with the following structure:
{
    "thought": "Reasoning about what to do next",
    "action": "The generic action to take (navigate, type, click, read, finish)",
    "selector": "The playwright selector to interact with (if applicable), or text to click",
    "value": "The value to type (if applicable)",
    "answer": "The final answer found (if applicable)"
}

If a cookie banner blocks actions, accept it first.
When searching, use the search option to find Venice and open the relevant location page.
"""

    async def call_agent(self, state: AgentState):
        """Decides the next action based on current state and page content."""
        print(f"\n--- Step {state['step_count'] + 1} ---")
        
        # Get observation
        page_content = await get_page_content(self.page)
        
        # Prepare messages
        # We always want the system prompt, the task, and the connection to recent history.
        # To avoid context window explosion in long loops, we could trim history, 
        # but for this demo rely on the state's message list.
        
        current_observation = f"Current Page Content (truncated):\n{page_content}\n\nWhat is your next move?"
        
        # We construct the call explicitly to ensure system prompt is always there
        # and we append the new observation to the state's messages
        messages = [SystemMessage(content=self.system_prompt)] + state['messages'] + [HumanMessage(content=current_observation)]
        
        print("Asking Agent...")
        response = await self.model.ainvoke(messages)
        content = response.content
        print(f"Agent Response: {content}")

        # Extract token usage if available
        usage = {}
        if hasattr(response, "response_metadata"):
            usage = response.response_metadata.get("token_usage", {}) or {}
        if not usage and hasattr(response, "usage_metadata"):
            usage = response.usage_metadata or {}

        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

        step_tokens = {
            "step": state["step_count"] + 1,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        print(f"Tokens this step: {step_tokens}")
        
        try:
            decision = json.loads(content)
        except json.JSONDecodeError:
            print("Failed to decode JSON from LLM")
            decision = {"action": "wait", "thought": "Failed to decode JSON"}

        # Return state update
        return {
            "messages": [HumanMessage(content=current_observation), AIMessage(content=content)],
            "next_action": decision,
            "step_count": state["step_count"] + 1
            ,
            "token_log": [step_tokens],
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + prompt_tokens,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + completion_tokens,
            "total_tokens": state.get("total_tokens", 0) + total_tokens,
        }

    async def execute_action(self, state: AgentState):
        """Executes the specific action decided by the agent."""
        decision = state["next_action"]
        action = decision.get("action")
        selector = decision.get("selector")
        value = decision.get("value")
        
        if action == "finish":
            print(f"\nSUCCESS! Found answer: {decision.get('answer')}")
            return {"final_answer": decision.get('answer')}
        
        elif action == "click":
            print(f"Clicking '{selector}'...")
            # Special-case cookie consent to avoid span-only matches
            if selector in {"text=Accept additional cookies", "text=Yes, I agree"}:
                try:
                    await self.page.locator("button:has-text('Accept additional cookies'), button:has-text('Yes, I agree')").first.click(timeout=3000)
                    return {}
                except Exception as e:
                    print(f"Cookie consent click failed: {e}")
            try:
                # Try selector first as strict selector
                await self.page.click(selector, timeout=2000)
            except Exception:
                if STRICT_ACTIONS:
                    # Allow strict text= selectors by translating to get_by_text
                    if selector and selector.startswith("text="):
                        text_target = selector.replace("text=", "").strip().strip("\"").strip("'")
                        try:
                            await self.page.get_by_text(text_target, exact=False).first.click(timeout=2000)
                            return {}
                        except Exception as e:
                            print(f"Click failed in strict mode: {e}")
                            if text_target == "Accept additional cookies":
                                # BBC cookie banner sometimes uses a button with a span child
                                try:
                                    await self.page.locator("button:has-text('Accept additional cookies')").first.click(timeout=2000)
                                    return {}
                                except Exception as e2:
                                    print(f"Cookie button click failed: {e2}")
                            return {}
                    print("Click failed in strict mode.")
                    return {}
                try:
                    # Try as text if strict selector failed
                    text_target = selector
                    if selector and selector.startswith("text="):
                        text_target = selector.replace("text=", "").strip().strip("\"").strip("'")
                    await self.page.get_by_text(text_target, exact=False).first.click(timeout=2000)
                except Exception as e:
                    print(f"Click failed: {e}")
                    
        elif action == "type":
            print(f"Typing '{value}' into '{selector}'...")
            if STRICT_ACTIONS:
                try:
                    await self.page.fill(selector, value)
                    await self.page.keyboard.press("Enter")
                except Exception as e:
                    print(f"Typing failed in strict mode: {e}")
                return {}
            # If search input is hidden, open the search panel
            try:
                input_visible = await self.page.locator("#ls-c-search__input-label, input[type='search']").first.is_visible()
            except Exception:
                input_visible = False
            if not input_visible:
                try:
                    await self.page.locator(".ls-c-search__button, button[aria-label*='Search'], button[aria-label*='search']").first.click(timeout=2000)
                    print("Opened search panel.")
                except Exception as e:
                    print(f"Search panel open failed: {e}")

            # Ensure the BBC search input is available before typing
            try:
                await self.page.wait_for_selector("#ls-c-search__input-label, input[type='search']", timeout=5000)
            except Exception:
                print("Search input not immediately visible; continuing with fallbacks...")

            typed_ok = False
            try:
                # Try to fill strictly
                await self.page.fill(selector, value)
                typed_ok = True
            except:
                # Try to find by placeholder or label if selector fails
                try:
                        await self.page.get_by_placeholder(selector, exact=False).fill(value)
                        typed_ok = True
                except:
                    print(f"Typing failed for {selector} - trying generic search ID")
                    try:
                        # Fallback for BBC specific common ID if generic selector fails
                         await self.page.fill("#ls-c-search__input-label", value)
                         typed_ok = True
                    except Exception as e:
                        print(f"All typing attempts failed: {e}")
                        # Final fallbacks: label/role-based search input
                        try:
                            await self.page.get_by_label("Enter a town, city or UK postcode", exact=False).fill(value)
                            typed_ok = True
                        except Exception:
                            try:
                                await self.page.get_by_role("searchbox").fill(value)
                                typed_ok = True
                            except Exception as e2:
                                print(f"Role-based searchbox typing failed: {e2}")
                                try:
                                    # Last resort: any input that looks like search
                                    await self.page.locator("input[id*='search'], input[name*='search']").first.fill(value)
                                    typed_ok = True
                                except Exception as e3:
                                    print(f"Generic search input typing failed: {e3}")
                                    # Dump visible inputs for debugging
                                    try:
                                        inputs = await self.page.evaluate(
                                            """
                                            () => Array.from(document.querySelectorAll('input'))
                                                .map(i => ({
                                                    id: i.id,
                                                    name: i.name,
                                                    type: i.type,
                                                    placeholder: i.placeholder,
                                                    ariaLabel: i.getAttribute('aria-label')
                                                }))
                                            """
                                        )
                                        print(f"DEBUG inputs: {inputs}")
                                    except Exception as e4:
                                        print(f"Failed to dump inputs: {e4}")
                                    return {}
                                return {}

            if not typed_ok:
                return {}

            # Try to click the first suggestion if it appears
            try:
                suggestion = self.page.locator(".ls-c-search__results a, ul[role='listbox'] li, .ls-c-search__results li a").first
                await suggestion.click(timeout=3000)
                print("Clicked first suggestion.")
            except Exception:
                # Fallback: click submit button if present, otherwise press Enter
                try:
                    await self.page.locator(".ls-c-search__submit, button[type='submit']").first.click(timeout=2000)
                    print("Clicked search submit button.")
                except Exception:
                    await self.page.keyboard.press("Enter")
                    print("Pressed Enter, waiting for navigation...")

            try:
                # Wait for navigation or results to appear
                await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass
                
        elif action == "navigate":
            target_url = decision.get("value") or URL
            print(f"Navigating to {target_url}...")
            try:
                if isinstance(target_url, str) and target_url.lower() == "refresh":
                    await self.page.reload(wait_until="commit", timeout=30000)
                else:
                    await self.page.goto(target_url, wait_until="commit", timeout=30000)
            except Exception as e:
                print(f"Navigation failed: {e}")

        elif action == "wait":
            print("Waiting...")
            await asyncio.sleep(2)
        
        # Implicit wait after actions for page load
        await asyncio.sleep(3)
        return {}

    def should_continue(self, state: AgentState) -> Literal["execute_action", END]:
        if state.get("final_answer"):
            return END
        if state["step_count"] >= 16:
            print("Max steps reached.")
            return END
        return "execute_action"


async def run_agent():
    print("Starting Playwright...")
    async with async_playwright() as p:
        try:
            print("Attempting to connect to remote browser...")
            # Connect to the remote browser container
            # Added timeout to connect to fail fast
            browser = await p.chromium.connect("ws://localhost:3000", timeout=5000)
            print("Connected to remote browser container.")
        except Exception as e:
            print(f"Could not connect to remote browser at ws://localhost:3000: {e}")
            print("Falling back to local browser launch...")
            browser = await p.chromium.launch(headless=False)
            
        print("Creating context...")
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=1,
            has_touch=False,
            is_mobile=False,
            java_script_enabled=True,
            locale="en-GB",
            timezone_id="Europe/London",
            permissions=["geolocation"],
            geolocation={"latitude": 51.5074, "longitude": -0.1278}, # London
            ignore_https_errors=True,
            extra_http_headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
                "Accept-Language": "en-GB,en;q=0.9",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-User": "?1",
                "Sec-Fetch-Dest": "document",
            }
        )
        
        # Manual Stealth Implementation - Apply to Context instead of Page for better reliability
        # 1. Override navigator.webdriver
        await context.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        # 2. Mock plugins (basic)
        await context.add_init_script("""
            Object.defineProperty(navigator, 'plugins', {
                get: () => [1, 2, 3, 4, 5],
            });
        """)
        
        # 3. Mock languages (if not already set by context)
        await context.add_init_script("""
            Object.defineProperty(navigator, 'languages', {
                get: () => ['en-GB', 'en-US', 'en'],
            });
        """)
        
        # 4. Mock window.chrome
        await context.add_init_script("""
            window.chrome = {
                runtime: {},
                loadTimes: function() {},
                csi: function() {},
                app: {}
            };
        """)
        
        print("Creating page...")
        page = await context.new_page()
        
        # Verify stealth
        webdriver = await page.evaluate("navigator.webdriver")
        print(f"DEBUG: navigator.webdriver = {webdriver}")

        print(f"Navigating to {URL}...")
        
        # Additional manual headers just in case
        await page.set_extra_http_headers({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Accept-Language": "en-GB,en;q=0.9",
        })
        
        print(f"Navigating to {URL}...")
        try:
             # Timeout is in milliseconds. 30000ms = 30 seconds.
             # Changing wait_until to 'commit' to return as soon as server responds, 
             # preventing hang on resource loading.
             await page.goto(URL, wait_until="commit", timeout=30000)
             print("Navigation started (commit reached). Waiting for load state...")
             
             # Optionally wait for a more stable state with a separate timeout
             try:
                 await page.wait_for_load_state("domcontentloaded", timeout=30000)
                 print("DOM Content Loaded.")
             except:
                 print("DOM load timeout, proceeding anyway...")
                 
        except Exception as e:
             print(f"Navigation error or timeout: {e}")
        
        await page.wait_for_timeout(2000)

        # Initialize Agent Class
        agent = BrowserAgent(page)

        # Build Graph
        workflow = StateGraph(AgentState)

        workflow.add_node("agent", agent.call_agent)
        workflow.add_node("execute_action", agent.execute_action)

        workflow.set_entry_point("agent")
        
        workflow.add_conditional_edges(
            "agent",
            agent.should_continue,
            {
                "execute_action": "execute_action",
                END: END
            }
        )
        
        workflow.add_edge("execute_action", "agent")

        app = workflow.compile()

        # Run It
        initial_state = {
            "messages": [HumanMessage(content=f"Task: {GOAL}")],
            "step_count": 0,
            "next_action": {},
            "final_answer": None,
            "token_log": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0
        }

        print("Starting LangGraph Agent Loop...")
        # Since we use async nodes, we use ainvoke
        try:
             final_state = await app.ainvoke(initial_state)
             
             print("\nWorkflow Finished.")
             if final_state.get("final_answer"):
                 print(f"Final Result: {final_state['final_answer']}")
             else:
                 print("Did not find answer within step limit.")

             # Token usage summary
             print("\nToken Usage Summary:")
             print(f"Total prompt tokens: {final_state.get('total_prompt_tokens', 0)}")
             print(f"Total completion tokens: {final_state.get('total_completion_tokens', 0)}")
             print(f"Total tokens: {final_state.get('total_tokens', 0)}")
             print("Per-step token usage:")
             for entry in final_state.get("token_log", []):
                 print(entry)

        except Exception as e:
             print(f"Error in LangGraph execution: {e}")
             import traceback
             traceback.print_exc()

        await browser.close()

if __name__ == "__main__":
    asyncio.run(run_agent())

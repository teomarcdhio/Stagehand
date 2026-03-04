import { Stagehand } from "@browserbasehq/stagehand";
import dotenv from "dotenv";

dotenv.config();

async function main() {
  const stagehand = new Stagehand({
    env: "LOCAL",
    experimental: true,
    verbose: 1,
    localBrowserLaunchOptions: {
      headless: true,
      args: ["--no-sandbox", "--disable-setuid-sandbox"],
    },
  });

  await stagehand.init();
  const page = stagehand.context.pages()[0];

  try {
    await page.goto("https://www.tokyodev.com/jobs", { waitUntil: "domcontentloaded" });

    const agent = stagehand.agent({
      model: "openai/gpt-5-nano",
      systemPrompt:
        "You are an autonomous browser agent. Complete the task in as few steps as possible. If a cookie banner blocks actions, accept it first.",
    });

    const instruction =
      "On TokyoDev, list all jobs based on this filter; Japanese Requirement: none and Category: Devops.";

    const result = await agent.execute({
      instruction,
      maxSteps: 12,
    });

    let output = result.output as any;
    if (!output) {
      const retryInstruction =
        "If you did not return results, retry the TokyoDev filters and return the results as JSON.";
      const retry = await agent.execute({
        instruction: retryInstruction,
        maxSteps: 15,
      });
      output = retry.output as any;
    }

    if (output) {
      console.log("Devops Jobs results:", JSON.stringify(output, null, 2));
    } else {
      console.log("Devops Jobs results: undefined");
    }

    if (result.usage) {
      console.log("\nStagehand usage (reported):", result.usage);
    }
  } catch (error) {
    console.error("Error running Stagehand:", error);
  } finally {
    await stagehand.close();
  }
}

main().catch(console.error);

import { Stagehand } from "@browserbasehq/stagehand";
import { z } from "zod";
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
    await page.goto("https://www.ign.com/uk", { waitUntil: "domcontentloaded" });

    const agent = stagehand.agent({
      model: "openai/gpt-5-nano",
      systemPrompt:
        "You are an autonomous browser agent. Complete the task in as few steps as possible. If a cookie banner blocks actions, accept it first.",
    });

    const schema = z.object({
      results: z
        .array(
          z.object({
            title: z.string().describe("Article title"),
            url: z.string().describe("Article URL"),
            published: z.string().describe("Published date, if visible"),
          })
        )
        .describe("Logitech-related IGN news results"),
    });

    const instruction =
      "On IGN UK, under the tech section,search for Logitech. If there is a News filter or tab, open it. Return the top 5 Logitech-related results with title, URL, and published date if shown.";

    const result = await agent.execute({
      instruction,
      maxSteps: 12,
      output: schema,
    });

    let output = result.output as any;
    if (!output || !Array.isArray(output.results) || output.results.length === 0) {
      const retryInstruction =
        "If the News filter has no results, switch to All results. Return the top 5 Logitech-related results with title, URL, and published date if shown.";
      const retry = await agent.execute({
        instruction: retryInstruction,
        maxSteps: 10,
        output: schema,
      });
      output = retry.output as any;
    }

    if (output) {
      console.log("IGN Logitech results:", JSON.stringify(output, null, 2));
    } else {
      console.log("IGN Logitech results: undefined");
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

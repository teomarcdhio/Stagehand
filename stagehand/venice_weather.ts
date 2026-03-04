import { Stagehand } from "@browserbasehq/stagehand";
import { z } from "zod";
import dotenv from "dotenv";
import { encoding_for_model } from "tiktoken";

dotenv.config();

async function main() {
  const enc = encoding_for_model("gpt-5-nano");
  const tokenLog: Array<{ step: string; promptTokens: number; outputTokens?: number }> = [];
  const countTokens = (text: string) => enc.encode(text).length;
  const hasPlaceholders = (forecast: any) => {
    if (!forecast || !Array.isArray(forecast)) return true;
    return forecast.some((d) => d.high === "—" || d.low === "—" || d.condition === "—");
  };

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
    await page.goto("https://www.bbc.co.uk/weather", { waitUntil: "domcontentloaded" });

    const agent = stagehand.agent({
      model: "openai/gpt-5-nano",
      systemPrompt:
        "You are an autonomous browser agent. Complete the task in as few steps as possible. If a cookie banner blocks actions, accept it first. If searching, open the search input if needed, type Venice, and click the first suggestion.",
    });

    const schema = z.object({
      forecast: z
        .array(
          z.object({
            day: z.string().describe("Day name"),
            condition: z.string().describe("Weather condition"),
            high: z.string().describe("High temperature"),
            low: z.string().describe("Low temperature"),
          })
        )
        .describe("3-day forecast"),
    });

    const instruction =
      "On BBC Weather, search for Venice, Italy. Then extract the next 3 days of forecast for Venice. Include day name, condition, high, and low temperatures.";

    tokenLog.push({ step: "agent:instruction", promptTokens: countTokens(instruction) });

    const result = await agent.execute({
      instruction,
      maxSteps: 12,
      output: schema,
    });

    let output = result.output as any;
    if (!output || hasPlaceholders(output.forecast)) {
      const retryInstruction =
        "Wait until the 3-day forecast shows real temperatures (values with degrees, not dashes). Then extract day name, condition, high, and low temperatures again.";
      tokenLog.push({ step: "agent:retry-instruction", promptTokens: countTokens(retryInstruction) });
      const retry = await agent.execute({
        instruction: retryInstruction,
        maxSteps: 6,
        output: schema,
      });
      output = retry.output as any;

      if (retry.usage) {
        console.log("\nStagehand usage (reported, retry):", retry.usage);
      }
    }

    const outputText = JSON.stringify(output || {});
    tokenLog.push({
      step: "agent:output",
      promptTokens: 0,
      outputTokens: countTokens(outputText),
    });

    if (output) {
      console.log("Venice 3-day forecast:", JSON.stringify(output, null, 2));
    } else {
      console.log("Venice 3-day forecast: undefined");
    }

    if (result.usage) {
      console.log("\nStagehand usage (reported):", result.usage);
      const inputTokens = result.usage.input_tokens || 0;
      const outputTokens = result.usage.output_tokens || 0;
      const totalTokens = (result.usage.input_tokens || 0) + (result.usage.output_tokens || 0);
      console.log("Stagehand tokens (reported):", {
        inputTokens,
        outputTokens,
        totalTokens,
      });
    }

    const totalPromptTokens = tokenLog.reduce((sum, entry) => sum + entry.promptTokens, 0);
    const totalOutputTokens = tokenLog.reduce((sum, entry) => sum + (entry.outputTokens || 0), 0);
    console.log("\nApprox Token Usage (tiktoken, gpt-5-nano):");
    for (const entry of tokenLog) {
      console.log(entry);
    }
    console.log("Total prompt tokens:", totalPromptTokens);
    console.log("Total output tokens:", totalOutputTokens);
    console.log("Total tokens:", totalPromptTokens + totalOutputTokens);
  } catch (error) {
    console.error("Error running Stagehand:", error);
  } finally {
    enc.free();
    await stagehand.close();
  }
}

main().catch(console.error);

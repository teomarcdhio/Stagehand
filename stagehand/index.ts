import { Stagehand } from "@browserbasehq/stagehand";
import { z } from "zod";
import dotenv from "dotenv";

dotenv.config();

async function main() {
  const stagehand = new Stagehand({
    env: "LOCAL", // or "BROWSERBASE"
    verbose: 1,
    localBrowserLaunchOptions: {
      headless: true,
      args: ["--no-sandbox", "--disable-setuid-sandbox"],
    },
  });

  await stagehand.init();
  const page = stagehand.context.pages()[0];
  
  try {
    // Navigate to a site
    await page.goto("https://www.ign.com/news");

    // Use AI action
    // await stagehand.act("click on the stagehand repo"); 
    
    // Extract data
    const schema = z.object({
      news: z.array(z.object({
        title: z.string(),
        url: z.string().describe("The absolute HTTP URL of the article link"),
        description: z.string(),
      })),
    });

    // @ts-ignore
    const data = await stagehand.extract(
      "extract the latest 5 news from the list. For the 'url', make sure to extract the absolute href attribute.",
      schema,
    );
    
    console.log("Extracted Data:", JSON.stringify(data, null, 2));
  } catch (error) {
    console.error("Error running Stagehand:", error);
  } finally {
    await stagehand.close();
  }
}

main().catch(console.error);

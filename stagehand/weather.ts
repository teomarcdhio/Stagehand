import { Stagehand } from "@browserbasehq/stagehand";
import { z } from "zod";
import dotenv from "dotenv";
// import { Page } from "playwright";

dotenv.config();

async function main() {
  const stagehand = new Stagehand({
    env: "LOCAL",
    verbose: 1,
    localBrowserLaunchOptions: {
      headless: true,
      args: ["--no-sandbox", "--disable-setuid-sandbox"],
    },
  });

  await stagehand.init();
  const page = stagehand.context.pages()[0] as any;
  
  try {
    // Navigate to BBC Weather
    await page.goto("https://www.bbc.co.uk/weather");

    // Search for a location (e.g., London)
    await stagehand.act("Type 'London' into the location search bar");
    
    // waiting for the dropdown to appear
    await page.waitForTimeout(1000);

    // Click the search button or the suggestion
    await stagehand.act("Click the search button (magnifying glass icon) next to the input");

    // Wait for navigation
    await page.waitForLoadState("domcontentloaded");

    // Click result if needed, or if Enter took us directly there (BBC usually goes to a search results page)
    const url = page.url();
    if (!url.includes("/weather/")) {
       await stagehand.act("Click on the link for 'London, Greater London'");
       await page.waitForLoadState("domcontentloaded");
    }

    // Extract data
    
    // Extract data
    const schema = z.object({
      forecast: z.array(z.object({
        day: z.string().describe("The day of the week, e.g. Monday"),
        date: z.string().describe("The date, e.g. 25 Feb"),
        highTemp: z.string().describe("The maximum temperature in Celsius"),
        lowTemp: z.string().describe("The minimum temperature in Celsius"),
        condition: z.string().describe("The weather condition description, e.g. Sunny intervals"),
      })),
    });

    // @ts-ignore
    const data = await stagehand.extract(
      "extract the weather forecast for the next 3 days from the daily forecast section. Make sure to get the 'High' and 'Low' temperatures.",
      schema,
    );
    
    console.log("Weather Forecast:", JSON.stringify(data, null, 2));
  } catch (error) {
    console.error("Error running Stagehand:", error);
  } finally {
    await stagehand.close();
  }
}

main().catch(console.error);

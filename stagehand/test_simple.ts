console.log("Hello from Stagehand container!");
import { Stagehand } from "@browserbasehq/stagehand";
console.log("Imported Stagehand");

async function main() {
  console.log("Initializing Stagehand...");
  try {
    const stagehand = new Stagehand({
        env: "LOCAL",
        headless: true, // impactful change: ensure headless is explicitly true
        verbose: 1,
    });
    await stagehand.init();
    console.log("Stagehand initialized.");
    await stagehand.close();
    console.log("Stagehand closed.");
  } catch (e) {
    console.error("Error:", e);
  }
}
main();

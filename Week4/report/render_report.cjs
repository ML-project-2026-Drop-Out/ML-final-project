const { chromium } = require('/tmp/team19-browser-qa/node_modules/playwright-core');
const path = require('node:path');
const fs = require('node:fs');

(async () => {
  const browser = await chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
  const page = await browser.newPage({viewport:{width:1100,height:1300}});
  await page.goto('file://' + path.join(__dirname,'Team19_Week4_TechnicalReport.html'),{waitUntil:'load'});
  await page.emulateMedia({media:'print'});
  await page.evaluate(()=>document.fonts.ready);
  const checks = await page.locator('.page').evaluateAll(pages=>pages.map(page=>{
    const content=page.querySelector('.content').getBoundingClientRect();
    const footer=page.querySelector('footer').getBoundingClientRect();
    const box=page.getBoundingClientRect();
    return {page:Number(page.dataset.page),contentHeight:Math.round(content.height),remaining:Math.round(footer.top-content.bottom-8),horizontalOverflow:page.scrollWidth>box.width+1};
  }));
  process.stdout.write(JSON.stringify(checks,null,2)+'\n');
  const out = path.join(__dirname,'..','Team19_Week4_TechnicalReport.pdf');
  await page.pdf({path:out,preferCSSPageSize:true,printBackground:true,displayHeaderFooter:false});
  const qa='/tmp/team19-report-qa';
  fs.mkdirSync(qa,{recursive:true});
  fs.writeFileSync(path.join(qa,'layout.json'),JSON.stringify(checks,null,2));
  await browser.close();
  if(checks.some(x=>x.remaining<0||x.horizontalOverflow)) process.exitCode=2;
})().catch(error=>{console.error(error);process.exit(1)});

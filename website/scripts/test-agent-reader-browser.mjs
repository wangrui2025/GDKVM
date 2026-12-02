import assert from "node:assert/strict";
import { preview } from "astro";
import { chromium, webkit } from "playwright";
import fs from "node:fs";
const catalog=JSON.parse(fs.readFileSync("dist/agent/site.json","utf8"));
const base=catalog.discovery.index.replace(/\/llms\.txt$/,"");
const server=await preview({server:{host:"127.0.0.1",port:0},logLevel:"silent"});
const origin="http://127.0.0.1:"+server.port;
const browsers={};
const profiles=[
  ["desktop",{viewport:{width:1440,height:900},permissions:["clipboard-read","clipboard-write"]}],
  ["tablet",{viewport:{width:1376,height:1032},deviceScaleFactor:2,isMobile:true,hasTouch:true}],
  ["phone",{viewport:{width:440,height:956},deviceScaleFactor:3,isMobile:true,hasTouch:true}],
];
try{
  assert.ok((await fetch(origin+catalog.discovery.catalog)).ok,"preview not reachable");
  browsers.desktop=await chromium.launch({channel:"chrome",headless:true});
  browsers.touch=await webkit.launch();
  for(const lang of ["en","zh"]) for(const [name,profile] of profiles) for(const colorScheme of ["light","dark"]){
    const desktop=name==="desktop";
    const ctx=await (desktop?browsers.desktop:browsers.touch).newContext({...profile,colorScheme});
    const page=await ctx.newPage();
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    const res=await page.goto(origin+base+"/"+lang+"/",{waitUntil:"domcontentloaded"});
    assert.equal(res.status(),200);
    await page.locator('footer a[href="'+catalog.readerPages[lang]+'"]').click();
    await page.waitForURL(origin+catalog.readerPages[lang]);
    await page.locator("[data-agent-reader]").waitFor();
    const text=await page.locator("[data-agent-context]").inputValue();
    assert.ok(text.includes(catalog.publication.sources[0].url));
    if(!desktop) {
      // Read permission cannot be auto-granted for WebKit. Keep the real write
      // and observe its value rather than triggering a native read prompt.
      await page.evaluate(()=>{
        const write=navigator.clipboard.writeText.bind(navigator.clipboard);
        Object.defineProperty(navigator.clipboard,"writeText",{configurable:true,value:async value=>{
          await write(value);
          document.documentElement.dataset.testCopied=value;
        }});
      });
    }
    const copy=page.locator("[data-agent-copy]");
    if(desktop) await copy.click(); else await copy.tap();
    const copied=await copy.getAttribute("data-copied");
    await page.waitForFunction(text=>document.querySelector("[data-agent-status]")?.textContent===text,copied);
    assert.equal(await page.evaluate(usesClipboard=>usesClipboard?navigator.clipboard.readText():document.documentElement.dataset.testCopied,desktop),text);
    const metrics=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));
    assert.ok(metrics.scroll<=metrics.width+1,"horizontal overflow");
    await page.goto(origin+catalog.readerPages[lang]);
    await page.evaluate(()=>Object.defineProperty(navigator.clipboard,"writeText",{configurable:true,value:async()=>{throw Error("clipboard denied in test")}}));
    await page.locator("[data-agent-copy]").click();
    await page.waitForFunction(()=>document.querySelector("[data-agent-details]")?.open);
    assert.ok(await page.locator("[data-agent-context]").evaluate(x=>x.selectionEnd>x.selectionStart));
    assert.deepEqual(errors,[]);
    await ctx.close();
    console.log("PASS "+catalog.site+" "+lang+" "+name+" "+colorScheme+" homepage navigation / real copy / manual fallback / no overflow");
  }
  for(const lang of ["en","zh"]){
    const ctx=await browsers.touch.newContext({...profiles[2][1],javaScriptEnabled:false});
    const page=await ctx.newPage();
    await page.goto(origin+catalog.readerPages[lang]);
    await page.locator("[data-agent-details] summary").click();
    assert.ok((await page.locator("[data-agent-context]").inputValue()).includes(catalog.publication.sources[0].url));
    await ctx.close();
    console.log("PASS "+catalog.site+" "+lang+" no-JS copy");
  }
}finally{await Promise.all(Object.values(browsers).map(browser=>browser.close()));await server.stop();}

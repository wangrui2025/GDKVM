import assert from "node:assert/strict";
import { preview } from "astro";
import { chromium } from "playwright";
import fs from "node:fs";
const catalog=JSON.parse(fs.readFileSync("dist/agent/site.json","utf8"));
const base=catalog.discovery.index.replace(/\/llms\.txt$/,"");
const server=await preview({server:{host:"127.0.0.1",port:0},logLevel:"silent"});
const origin="http://127.0.0.1:"+server.port;
const profile = {
  viewport: {width: 1280, height: 800},
  deviceScaleFactor: 2,
  permissions: ["clipboard-read", "clipboard-write"],
};
let browser;
try{
  assert.ok((await fetch(origin+catalog.discovery.catalog)).ok,"preview not reachable");
  browser = await chromium.launch();
  for(const lang of ["en","zh"]) for(const colorScheme of ["light","dark"]){
    const ctx=await browser.newContext({...profile,colorScheme});
    const page=await ctx.newPage();
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    const res=await page.goto(origin+base+"/"+lang+"/",{waitUntil:"domcontentloaded"});
    assert.equal(res.status(),200);
    const readerLink=page.locator('footer a[href="'+catalog.readerPages[lang]+'"]');
    await readerLink.scrollIntoViewIfNeeded();
    await Promise.all([
      page.waitForURL(origin+catalog.readerPages[lang],{waitUntil:"domcontentloaded"}),
      readerLink.click(),
    ]);
    await page.locator("[data-agent-reader]").waitFor();
    const text=await page.locator("[data-agent-context]").inputValue();
    assert.ok(text.includes(catalog.publication.sources[0].url));
    const copy=page.locator("[data-agent-copy]");
    await copy.click();
    const copied=await copy.getAttribute("data-copied");
    await page.waitForFunction(text=>document.querySelector("[data-agent-status]")?.textContent===text,copied);
    assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),text);
    const metrics=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));
    assert.ok(metrics.scroll<=metrics.width+1,"horizontal overflow");
    await page.goto(origin+catalog.readerPages[lang]);
    await page.evaluate(()=>Object.defineProperty(navigator.clipboard,"writeText",{configurable:true,value:async()=>{throw Error("clipboard denied in test")}}));
    await copy.click();
    await page.waitForFunction(()=>document.querySelector("[data-agent-details]")?.open);
    assert.ok(await page.locator("[data-agent-context]").evaluate(x=>x instanceof HTMLTextAreaElement && x.selectionEnd>x.selectionStart));
    assert.deepEqual(errors,[]);
    await ctx.close();
    console.log("PASS "+catalog.site+" "+lang+" desktop "+colorScheme+" homepage navigation / real copy / manual fallback / no overflow");
  }
  for(const lang of ["en","zh"]){
    const ctx=await browser.newContext({...profile,javaScriptEnabled:false});
    const page=await ctx.newPage();
    await page.goto(origin+catalog.readerPages[lang]);
    await page.locator("[data-agent-details] summary").click();
    assert.ok((await page.locator("[data-agent-context]").inputValue()).includes(catalog.publication.sources[0].url));
    await ctx.close();
    console.log("PASS "+catalog.site+" "+lang+" no-JS copy");
  }
} finally {
  try { await browser?.close(); } finally { await server.stop(); }
}

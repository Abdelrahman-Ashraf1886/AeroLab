const { chromium }=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 try {
 const page=await browser.newPage({viewport:{width:1536,height:900},deviceScaleFactor:1});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(process.env.AEROLAB_URL||'http://127.0.0.1:8181/test-v3.html');
 const ready=()=>page.waitForFunction(()=>document.getElementById('loader').classList.contains('hidden'),{},{timeout:60000});
 await ready();
 assert.equal(await page.locator('#metricPanels').textContent(),'600');
 assert.equal(await page.locator('#metricTraces').textContent(),'58');
 assert.equal(await page.locator('#vortexLegend').isVisible(),true);
 assert.equal(await page.locator('label').filter({hasText:/flap|hinge/i}).count(),0);
 await page.locator('#play').click();assert.match(await page.locator('#liveText').textContent(),/PAUSED/);
 await page.selectOption('#surface','cp');
 await page.locator('#openSection').click();
 assert.equal(await page.locator('#sectionMetrics .metric').count(),4);
 await page.selectOption('#sFoil','0012');await page.locator('#sAngle').fill('30');await page.locator('#sSolve').click();assert.equal(await page.locator('#stallSection').isVisible(),true);
 await page.getByRole('button',{name:'Wind tunnel',exact:true}).click();
 await page.locator('[data-jump="performance"]').click();
 assert.equal(await page.locator('#pmetrics .metric').count(),10);
 const defaultCl=await page.locator('#pmetrics .metric').first().innerText();
 await page.selectOption('#foil','4412');assert.notEqual(await page.locator('#pmetrics .metric').first().innerText(),defaultCl);
 await page.locator('#pa').fill('40');assert.equal(await page.locator('#stallPerf').isVisible(),true);
 await page.getByRole('button',{name:'Potential flows',exact:true}).click();
 await page.selectOption('#flowModel','Free vortex');assert.match(await page.locator('#eprobe').innerText(),/Stream ψ/);
 await page.getByRole('button',{name:'Wind tunnel',exact:true}).click();
 await page.selectOption('#shape','sphere');await ready();assert.equal(await page.locator('#metricTraces').textContent(),'35');
 assert.deepEqual(errors,[]);
 console.log('PASS: browser startup, 3D wake, pause, Cp, 2D transfer, airfoil selection, stall, performance transfer, elementary flows, sphere, no removed controls.');
 } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exit(1)});

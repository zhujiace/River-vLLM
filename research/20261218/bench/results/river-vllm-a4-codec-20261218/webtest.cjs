const {chromium}=require('playwright-core')
const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const fs=require('node:fs')
const data=JSON.parse(fs.readFileSync(__dirname+'/summary.json'))
;(async()=>{
const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--no-sandbox','--disable-gpu']})
try{
for(const width of [1366,390]){
 const page=await browser.newPage({viewport:{width,height:920}})
 const errors=[]
 page.on('pageerror',e=>errors.push(String(e)))
 await page.goto(pathToFileURL(__dirname+'/index.html').href)
 for(const b of [128,64]){
  await page.click('[data-b="'+b+'"]')
  assert.match(await page.locator('#headline').innerText(),new RegExp('B'+b))
  assert.ok((await page.locator('#speed').innerText()).includes(data.speed[b].codec.tpot.toFixed(3)))
  assert.ok((await page.locator('#replay').innerText()).includes(data.replay[b].us.joint.toFixed(2)))
  assert.equal(await page.locator('.bar').count(),11)
  assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth))
 }
 await page.click('a[href="#route-b"]')
 assert.equal(await page.locator('#route-b li').count(),3)
 assert.deepEqual(errors,[])
 console.log('verified viewport',width)
 await page.close()
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

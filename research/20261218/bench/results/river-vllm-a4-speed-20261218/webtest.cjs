const {chromium}=require("playwright-core")
const assert=require("node:assert/strict")
const {pathToFileURL}=require("node:url")
const f=require("node:fs")
const stats=JSON.parse(f.readFileSync(__dirname+"/summary.json"))
;(async()=>{
const b=await chromium.launch({executablePath:process.env.CHROME,args:["--no-sandbox","--disable-gpu"]})
try{
for(const width of [1320,390]){
 const p=await b.newPage({viewport:{width,height:920}})
 const errors=[]
 p.on('pageerror',e=>errors.push(String(e)))
 await p.goto(pathToFileURL(__dirname+'/index.html').href)
 await p.screenshot({path:'/tmp/a4-dashboard-'+width+'.png'})
 for(const batch of [1,64,128]){
  await p.getByRole("button",{name:"B"+batch,exact:true}).click()
  assert.equal(await p.locator('#layers .col').count(),16)
  await p.locator('#layers .col').nth(11).click()
  assert.match(await p.locator('#inspect').textContent(),/第 12 层/)
  assert.equal(await p.locator('#times tr').count(),batch===1?3:4)
  assert((await p.locator('#strip').textContent()).includes(stats.table[batch].a4.tpot.toFixed(3)))
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 }
 console.log(width,errors)
 assert.deepEqual(errors,[])
 await p.close()
}
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

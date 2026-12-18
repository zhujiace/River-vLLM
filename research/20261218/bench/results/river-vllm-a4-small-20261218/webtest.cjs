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
 await p.screenshot({path:'/tmp/a4-small-'+width+'.png'})
 for(const batch of [64,128]){
  await p.getByRole("button",{name:"B"+batch,exact:true}).click()
  assert((await p.locator('#times').textContent()).includes(stats.timing[batch].lean.tpot.toFixed(3)))
  assert.equal(await p.locator('#hw tr').count(),5)
  assert((await p.locator('#lead').textContent()).includes(stats.timing[batch].lean.depth.toFixed(2)))
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 }
 console.log(width,errors)
 assert.deepEqual(errors,[])
 await p.close()
}
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

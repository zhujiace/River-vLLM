const {chromium}=require('playwright-core');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
(async()=>{
const b=await chromium.launch({executablePath:process.env.CHROME,args:['--no-sandbox','--disable-gpu']});
try {
for (const w of [1320,390]){
const p=await b.newPage({viewport:{width:w,height:1000}});
let errors=[];
p.on('pageerror',e=>errors.push(String(e)));
await p.goto(pathToFileURL(__dirname+'/index.html').href);
await p.screenshot({path:'/tmp/b1board'+w+'.png'});
assert.equal(await p.locator('.route>div[id=a] .row,.route>div[id=b] .row').count(),5);
assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
await p.getByText('严格评分',{exact:true}).click();
await p.locator('#tau').getByText('阈值 0.50',{exact:true}).click();
assert.equal(await p.locator('.route>div[id=a] .row,.route>div[id=b] .row').count(),2);
if(process.argv.includes('--complete')){
  for (const t of ['0.70','0.50','0.80']){
    await p.locator('#tau').getByText('阈值 '+t,{exact:true}).click();
    for(const v of ['loss','win','repeat','all']){
      await p.locator('#filter').selectOption(v);
      if(await p.locator('#next').isEnabled()) await p.locator('#next').click();
    }
    assert.equal(await p.locator('.answer').count(),2);
    assert.equal(await p.locator('#table tr').count(),t==='0.70'?7:4);
  }
}
await p.locator("#example23").click();
assert.match(await p.locator("blockquote").textContent(),/第 23 题/);
await p.locator("#candidate").selectOption("b6144-70");
assert.match(await p.locator("blockquote").textContent(),/第 23 题/);
await p.locator("#example59").click();
assert.match(await p.locator(".answer").last().textContent(),/57\.00/);
console.log(w,await p.locator('#count').textContent(),errors);
assert.deepEqual(errors,[]);
await p.close();
}
} finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

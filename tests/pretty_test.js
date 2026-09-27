// 用真实数据里的 32 个脏实体名验证 pretty.js。
const { pretty, prettyShort, jsArg } = require('../web/static/pretty.js');

const CASES = [
  // [原始名, 期望]
  ['TNF- $α$', 'TNF- α'],                 // 源文本里就是这个样（$α$ 已经是 Unicode）
  ['IL-1 $eta$', 'IL-1 eta'],                  // 源文本把 β 丢成了 "eta"（转换损坏）
  ['$BDNF$', 'BDNF'],
  ['$FGF-2$', 'FGF-2'],
  ['$VEGF$', 'VEGF'],
  ['$IGF-1$', 'IGF-1'],
  ['$NMDA$ receptors', 'NMDA receptors'],
  ['TNF-$\\alpha$', 'TNF-α'],
  ['$\\beta$-glycerol phosphate', 'β-glycerol phosphate'],
  ['$\\gamma$-radiation', 'γ-radiation'],
  ['$\\beta_{1}$ integrin subunit', 'β₁ integrin subunit'],
  ['TGF-$\\beta_1$', 'TGF-β₁'],
  ['$\\rm CO_2$', 'CO₂'],
  ['elevated $\\mathrm { C O } _ { 2 }$ levels', 'elevated CO₂ levels'],
  ['elevated ${ \\mathsf { C O } } _ { 2}$ levels', 'elevated CO₂ levels'],
  ['$\\mathrm { C a ^ { 2 + } }$', 'Ca²⁺'],
  ['$\\mathrm { F e } _ { 3 } \\mathrm { O } _ { 4 }$', 'Fe₃O₄'],
  ['$^{60}\\text{Co}$', '⁶⁰Co'],
  ['$1 / 6 g$ lunar gravitational environment', '1/6 g lunar gravitational environment'],
  ['Phosphorylation of CD3 $^{v}$ and TCR zeta chains',
   'Phosphorylation of CD3 ᵛ and TCR zeta chains'],
  ['elevated ambient $’’$ levels', 'elevated ambient ’’ levels'],
  ['*M. mazei* archaea', 'M. mazei archaea'],
  // 正常名字不该被改坏
  ['p53', 'p53'],
  ['Bone Loss', 'Bone Loss'],
  ['spaceflight-associated neuro-ocular syndrome', 'spaceflight-associated neuro-ocular syndrome'],
  ['IL-6', 'IL-6'],
  ['$', ''],
  ['', ''],
  [null, ''],
  [undefined, ''],
  [42, '42'],
];

let fail = 0;
for (const [input, want] of CASES) {
  const got = pretty(input);
  const ok = got === want;
  if (!ok) fail += 1;
  console.log(`${ok ? 'OK  ' : 'FAIL'}  ${JSON.stringify(input)} -> ${JSON.stringify(got)}`
    + (ok ? '' : `   期望 ${JSON.stringify(want)}`));
}

// prettyShort 先归一化再截断
const long = '$1 / 6 g$ lunar gravitational environment';
console.log(`\nprettyShort: ${JSON.stringify(prettyShort(long, 20))}`);
if (!prettyShort(long, 20).startsWith('1/6')) { console.log('FAIL prettyShort 未先归一化'); fail += 1; }

/* --------------------------------------------------------------------------
   jsArg：把名字安全塞进内联 onclick 的 JS 字符串字面量。

   真实事故：点左侧检索出来的 `$\mathrm { F e } _ { 3 } \mathrm { O } _ { 4 }$`，
   右侧详情却说"没有这个实体"，而且名字显示成 `mathrmF e₃mathrmO₄`。
   原因是只用了 HTML 转义的 esc()：它不转义反斜杠，JS 解析字符串字面量时把
   `\m` 当成转义序列吃掉了反斜杠 —— 传过去的名字和 KG 里的不是同一个。

   这里做**完整的往返**验证：生成属性 → 模拟浏览器的 HTML 实体解码 → 当 JS 求值
   → 必须与原始名逐字节相同。
   -------------------------------------------------------------------------- */
const htmlUnesc = (s) => s.replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

console.log('\n--- jsArg 往返 ---');
for (const [input] of CASES) {
  const name = String(input === null || input === undefined ? '' : input);
  const attr = `loadEntity(${jsArg(name)})`;          // 写进 onclick="..." 的内容
  const jsSource = htmlUnesc(attr);                    // 浏览器解码实体后交给 JS 的源码
  let got;
  try {
    got = eval(jsSource.replace(/^loadEntity\(/, '(function loadEntity(x){return x})(')
      .replace(/\)$/, ')'));
  } catch (e) {
    console.log(`FAIL  求值失败 ${JSON.stringify(name)}: ${e.message}`);
    fail += 1;
    continue;
  }
  if (got !== name) {
    console.log(`FAIL  ${JSON.stringify(name)} -> ${JSON.stringify(got)}`);
    fail += 1;
  }
}
console.log(`  往返 ${CASES.length} 个名字，失败见上`);

// 反斜杠必须真的被转义（这是事故的核心）
const tricky = '$\\mathrm { F e } _ { 3 } \\mathrm { O } _ { 4 }$';
if (!jsArg(tricky).includes('\\\\mathrm')) {
  console.log('FAIL jsArg 没有把反斜杠转义成 \\\\');
  fail += 1;
}
// 单引号必须被处理掉，否则属性内的 JS 字符串会提前闭合
const quote = "it's a 'name'";
if (htmlUnesc(jsArg(quote)) !== JSON.stringify(quote)) {
  console.log('FAIL jsArg 对单引号处理不正确');
  fail += 1;
}

console.log(fail ? `\n${fail} 项失败` : '\n全部通过');
process.exit(fail ? 1 : 0);

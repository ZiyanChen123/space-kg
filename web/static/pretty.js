/*
 * pretty.js —— 展示层的名称归一化。
 *
 * 背景：知识图谱里的实体名常带 PDF→Markdown 转换（MinerU）遗留的 LaTeX，例如
 *
 *     $BDNF$                              $FGF-2$
 *     TNF-$\alpha$                        $\beta$-glycerol phosphate
 *     $\rm CO_2$                          elevated $\mathrm { C O } _ { 2 }$ levels
 *     $1 / 6 g$ lunar gravitational environment
 *
 * 这些标记在语料原文里就存在（已核对过 data/raw/md/ 下的 .md），抽取模型又原样
 * 抄进了实体名，而网页不渲染 LaTeX —— 于是用户看到一堆 $ 和反斜杠。
 *
 * 本文件只做**展示**归一化：把常见 LaTeX 片段还原成可读的 Unicode。
 * 绝不能用它去调接口或当实体标识 —— 原始名才是 KG 里的键。
 * 因此调用侧一律写成 `pretty(x.name)` 仅用于显示，传参仍用 `x.name`。
 *
 * 实测数据里出现的结构只有这几类，全部覆盖：
 *   $...$ 包裹、\alpha/\beta/\gamma 等希腊字母、\mathrm{}/\mathsf{} 等字体命令、
 *   _{n} 下标、^{n} 上标、\{ \} 分组、*斜体* 标记。
 */
(function (global) {
  'use strict';

  var SYMBOLS = {
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε',
    zeta: 'ζ', eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ',
    mu: 'μ', nu: 'ν', xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ',
    upsilon: 'υ', phi: 'φ', varphi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω',
    Alpha: 'Α', Beta: 'Β', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ',
    Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
    times: '×', pm: '±', mp: '∓', leq: '≤', le: '≤', geq: '≥', ge: '≥',
    neq: '≠', ne: '≠', approx: '≈', sim: '∼', propto: '∝', cdot: '·',
    cdots: '⋯', ldots: '…', dots: '…', rightarrow: '→', to: '→',
    leftarrow: '←', leftrightarrow: '↔', infty: '∞', partial: '∂',
    nabla: '∇', sum: '∑', prod: '∏', int: '∫', sqrt: '√', deg: '°',
    percent: '%', circ: '∘', prime: '′', ell: 'ℓ', hbar: 'ℏ',
  };

  var SUB = {
    '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄', '5': '₅', '6': '₆',
    '7': '₇', '8': '₈', '9': '₉', '+': '₊', '-': '₋', '−': '₋', '=': '₌',
    '(': '₍', ')': '₎', 'a': 'ₐ', 'e': 'ₑ', 'o': 'ₒ', 'x': 'ₓ', 'i': 'ᵢ',
    'j': 'ⱼ', 'n': 'ₙ', 'm': 'ₘ', 't': 'ₜ',
  };

  var SUP = {
    '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶',
    '7': '⁷', '8': '⁸', '9': '⁹', '+': '⁺', '-': '⁻', '−': '⁻', '=': '⁼',
    '(': '⁽', ')': '⁾',
    'a': 'ᵃ', 'b': 'ᵇ', 'c': 'ᶜ', 'd': 'ᵈ', 'e': 'ᵉ', 'f': 'ᶠ', 'g': 'ᵍ',
    'h': 'ʰ', 'i': 'ⁱ', 'j': 'ʲ', 'k': 'ᵏ', 'l': 'ˡ', 'm': 'ᵐ', 'n': 'ⁿ',
    'o': 'ᵒ', 'p': 'ᵖ', 'r': 'ʳ', 's': 'ˢ', 't': 'ᵗ', 'u': 'ᵘ', 'v': 'ᵛ',
    'w': 'ʷ', 'x': 'ˣ', 'y': 'ʸ', 'z': 'ᶻ',
  };

  // 允许一层嵌套花括号：\mathrm{Ca^{2+}} 这种写法很常见，用 [^{}]* 会匹配不到，
  // 于是 \mathrm 落到"未知命令直接丢弃"的分支，里头的空格就留下来了。
  var FONT_CMD = /\\(?:mathrm|mathsf|mathbf|mathit|text|textrm|rm|bf|it|sf)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/gi;

  function toScript(text, table) {
    return String(text).split('').map(function (ch) {
      return table[ch] !== undefined ? table[ch] : ch;
    }).join('');
  }

  /**
   * 把一段不含 $ 定界符的 LaTeX 片段渲染成可读文本。
   *
   * 关键预处理：**数学模式里的空格只是排版**。语料里的写法很随意，同一份文档里
   * 既有 `$\mathrm{CO}_2$` 也有 `$\mathrm { C O } _ { 2 }$` —— 后者如果不去掉
   * 那些空格，`_{2}` 就匹配不上，下标会原样漏出来。所以先把 `_ ^ { } \` 周围的
   * 空格一律抹掉，再解析。
   */
  function renderMath(src) {
    var t = src;

    // \text{...} 里的空格是有意义的（多词短语），先挖出来保护
    var protectedTexts = [];
    t = t.replace(/\\(?:text|textrm)\s*\{([^{}]*)\}/gi, function (_m, inner) {
      protectedTexts.push(inner);
      return '\u0000' + (protectedTexts.length - 1) + '\u0000';
    });

    t = t.replace(/\s*([_^{}\\])\s*/g, '$1');      // 数学模式空格无意义
    // 花括号内部的空格同样无意义：\mathrm{C O} 是 "CO"，^{2 +} 是 "2+"
    t = t.replace(FONT_CMD, function (_m, inner) { return inner.replace(/\s+/g, ''); });
    t = t.replace(/_\{([^{}]*)\}|_([0-9A-Za-z+\-=()])/g,
      function (_m, braced, single) {
        var s = braced !== undefined ? braced : single;
        return toScript(String(s).replace(/\s+/g, ''), SUB);
      });
    t = t.replace(/\^\{([^{}]*)\}|\^([0-9A-Za-z+\-=()])/g,
      function (_m, braced, single) {
        var s = braced !== undefined ? braced : single;
        return toScript(String(s).replace(/\s+/g, ''), SUP);
      });
    t = t.replace(/\\([a-zA-Z]+)/g, function (_m, nm) {
      return SYMBOLS[nm] !== undefined ? SYMBOLS[nm] : '';
    });
    t = t.replace(/[{}]/g, '');
    t = t.replace(/\s*([/+\-*=<>])\s*/g, '$1');    // 1 / 6 -> 1/6，但保留 "6 g" 里的空格
    t = t.replace(/\s{2,}/g, ' ');

    t = t.replace(/\u0000(\d+)\u0000/g, function (_m, i) { return protectedTexts[+i]; });
    return t.trim();
  }

  /**
   * 名称归一化（仅用于显示）。
   * 传入任何东西都安全；非字符串原样返回。
   */
  function pretty(value) {
    if (value === null || value === undefined) return '';
    if (typeof value !== 'string') return String(value);

    var t = value;
    // 1) 成对的 $...$ 走 LaTeX 渲染
    t = t.replace(/\$([^$]*)\$/g, function (_m, inner) { return renderMath(inner); });
    // 2) 未闭合的 $ 直接丢掉（转换残渣，留着只会碍眼）
    t = t.replace(/\$/g, '');
    // 3) 落在 $ 之外的行内命令与分组符号
    t = t.replace(FONT_CMD, '$1');
    t = t.replace(/\\([a-zA-Z]+)/g, function (_m, nm) {
      return SYMBOLS[nm] !== undefined ? SYMBOLS[nm] : '';
    });
    t = t.replace(/[{}]/g, '');
    // 4) markdown 斜体/粗体
    t = t.replace(/\*{1,3}([^*]+)\*{1,3}/g, '$1');
    // 5) 空格收尾：标点前不留空格，多余空白合并
    t = t.replace(/\s+([,.;:!?)])/g, '$1');
    t = t.replace(/\s*\/\s*/g, '/');
    t = t.replace(/\s{2,}/g, ' ');
    return t.trim();
  }

  /** 名字太长时截断（图谱节点标签用），先归一化再截。 */
  function prettyShort(value, maxLen) {
    var t = pretty(value);
    var n = maxLen === undefined ? 28 : maxLen;
    return t.length > n ? t.slice(0, n) + '…' : t;
  }

  /**
   * 把任意字符串安全地嵌进**内联 onclick 的 JS 字符串字面量**里。
   *
   * 必须用这个函数，不能只靠 HTML 转义的 esc()：esc() 不转义反斜杠，而实体名里
   * 恰恰有大量反斜杠（`$\\mathrm { F e } _ { 3 } \\mathrm { O } _ { 4 }$`）。
   * 一旦写成 onclick="loadEntity('$\\mathrm{...}$')"，JS 解析字符串字面量时会把
   * `\\m` 当成转义序列、把反斜杠吃掉，实参变成 `$mathrm{...}` —— **和 KG 里的名字
   * 不是同一个**，接口自然查不到，表现就是"点自己刚检索出来的实体，右侧说没找到"。
   *
   * JSON.stringify 生成的是合法 JS 字符串（反斜杠转义为 \\），再对引号做 HTML
   * 转义就能安全地放进双引号属性；浏览器解码实体后 JS 拿到的正是原字符串。
   */
  function jsArg(value) {
    var s = JSON.stringify(String(value === null || value === undefined ? '' : value));
    return s.replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  global.pretty = pretty;
  global.prettyShort = prettyShort;
  global.prettyMath = renderMath;
  global.jsArg = jsArg;

  // 供 node 直接 require 做单测（浏览器里被上面的 global 赋值覆盖，无副作用）
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      pretty: pretty, prettyShort: prettyShort, prettyMath: renderMath, jsArg: jsArg,
    };
  }
})(typeof window !== 'undefined' ? window : globalThis);

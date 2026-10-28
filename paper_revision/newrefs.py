# -*- coding: utf-8 -*-
"""Bibliographic metadata for the references added in the revision (rec 47-61).

Metadata verified against OpenAlex on 2026-10-27.
"""
from xml.sax.saxutils import escape

DB_ID = "sttdtrrvxzfvvueaf5xptzxlde0f9srxewf2"

NEW_REFS = [
    dict(rec=47,
         authors=["Battiston, Federico", "Cencetti, Giulia", "Iacopini, Iacopo", "Latora, Vito",
                  "Lucas, Maxime", "Patania, Alice", "Young, Jean-Gabriel", "Petri, Giovanni"],
         title="Networks beyond pairwise interactions: Structure and dynamics",
         venue="Physics Reports", year=2020, volume="874", issue="", pages="1-92",
         kind="journal", issn="0370-1573"),
    dict(rec=48,
         authors=["Galkin, Mikhail", "Trivedi, Priyansh", "Maheshwari, Gaurav", "Usbeck, Ricardo",
                  "Lehmann, Jens"],
         title="Message passing for hyper-relational knowledge graphs",
         venue="Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
         year=2020, volume="", issue="", pages="7346-7359", kind="conf"),
    dict(rec=49,
         authors=["Song, Linfeng", "Zhang, Yue", "Wang, Zhiguo", "Gildea, Daniel"],
         title="N-ary relation extraction using graph-state LSTM",
         venue="Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
         year=2018, volume="", issue="", pages="2226-2235", kind="conf"),
    dict(rec=50,
         authors=["Wei, Jiyao", "Guan, Saiping", "Li, Da", "Hou, Zhongni", "Su, Miao", "Guo, Yucan",
                  "Jin, Xiaolong", "Guo, Jiafeng", "Cheng, Xueqi"],
         title="A survey of link prediction in N-ary knowledge graphs",
         venue="Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
         year=2025, volume="", issue="", pages="28533-28555", kind="conf"),
    dict(rec=51,
         authors=["Ji, Shaoxiong", "Pan, Shirui", "Cambria, Erik", "Marttinen, Pekka", "Yu, Philip S."],
         title="A survey on knowledge graphs: Representation, acquisition, and applications",
         venue="IEEE Transactions on Neural Networks and Learning Systems", year=2022,
         volume="33", issue="2", pages="494-514", kind="journal", issn="2162-237X"),
    dict(rec=52,
         authors=["Zhu, Yuqi", "Wang, Xiaohan", "Chen, Jing", "Qiao, Shuofei", "Ou, Yixin",
                  "Yao, Yunzhi", "Deng, Shumin", "Chen, Huajun", "Zhang, Ningyu"],
         title="LLMs for knowledge graph construction and reasoning: recent capabilities and future opportunities",
         venue="World Wide Web", year=2024, volume="27", issue="5", pages="",
         kind="journal", issn="1386-145X"),
    dict(rec=53,
         authors=["Zheng, Lianmin", "Chiang, Wei-Lin", "Sheng, Ying", "Zhuang, Siyuan", "Wu, Zhanghao",
                  "Zhuang, Yonghao", "Lin, Zi", "Li, Dacheng", "Xing, Eric", "Zhang, Hao",
                  "Gonzalez, Joseph E."],
         title="Judging LLM-as-a-judge with MT-Bench and Chatbot Arena",
         venue="Advances in Neural Information Processing Systems", year=2023,
         volume="36", issue="", pages="46595-46623", kind="journal", issn="1049-5258"),
    dict(rec=54,
         authors=["Min, Sewon", "Krishna, Kalpesh", "Lyu, Xinxi", "Lewis, Mike", "Yih, Wen-tau",
                  "Koh, Pang Wei", "Iyyer, Mohit", "Zettlemoyer, Luke", "Hajishirzi, Hannaneh"],
         title="FActScore: fine-grained atomic evaluation of factual precision in long form text generation",
         venue="Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
         year=2023, volume="", issue="", pages="12076-12100", kind="conf"),
    dict(rec=55,
         authors=["Huang, Rizhuo", "Feng, Yifan", "Xue, Rundong", "Ying, Shihui", "Yong, Jun-Hai",
                  "Shi, Chuan", "Du, Shaoyi", "Gao, Yue"],
         title="Hyper-KGGen: A skill-driven knowledge extractor for high-quality knowledge hypergraph generation",
         venue="Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining",
         year=2026, volume="", issue="", pages="1898-1909", kind="conf"),
    dict(rec=56,
         authors=["Guo, Zirui", "Xia, Lianghao", "Yu, Yanhua", "Ao, Tu", "Huang, Chao"],
         title="LightRAG: Simple and fast retrieval-augmented generation",
         venue="Findings of the Association for Computational Linguistics: EMNLP 2025",
         year=2025, volume="", issue="", pages="10746-10761", kind="conf"),
    dict(rec=57,
         authors=["Dhuliawala, Shehzaad", "Komeili, Mojtaba", "Xu, Jing", "Răileanu, Roberta",
                  "Li, Xian", "Celikyilmaz, Asli", "Weston, Jason"],
         title="Chain-of-verification reduces hallucination in large language models",
         venue="Findings of the Association for Computational Linguistics: ACL 2024",
         year=2024, volume="", issue="", pages="3563-3578", kind="conf"),
    dict(rec=58,
         authors=["Es, Shahul", "James, Jithin", "Espinosa-Anke, Luis", "Schockaert, Steven"],
         title="RAGAS: automated evaluation of retrieval augmented generation",
         venue="Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations",
         year=2024, volume="", issue="", pages="150-158", kind="conf"),
    dict(rec=59,
         authors=["Agarwal, Dhruv", "Majumder, Bodhisattwa Prasad", "Adamson, Reece",
                  "Chakravorty, Megha", "Gavireddy, Satvika Reddy", "Parashar, Aditya",
                  "Surana, Harshit", "Dalvi Mishra, Bhavana", "McCallum, Andrew",
                  "Sabharwal, Ashish", "Clark, Peter A."],
         title="AutoDiscovery: open-ended scientific discovery via Bayesian surprise",
         venue="Advances in Neural Information Processing Systems", year=2025,
         volume="38", issue="", pages="28504-28542", kind="journal", issn="1049-5258"),
    dict(rec=60,
         authors=["Berrios, Daniel C.", "Galazka, Jonathan M.", "Grigorev, Kirill A.",
                  "Gebre, Samrawit", "Costes, Sylvain V."],
         title="NASA GeneLab: interfaces for the exploration of space omics data",
         venue="Nucleic Acids Research", year=2021, volume="49", issue="D1",
         pages="D1515-D1522", kind="journal", issn="0305-1048"),
    dict(rec=61,
         authors=["Overbey, Eliah G.", "Kim, JangKeun", "Tierney, Braden T.", "Park, Jiwoon",
                  "Houerbi, Nadia", "Lucaci, Alexander G.", "Medina, S.", "Damle, Namita",
                  "Najjar, Deena", "Grigorev, Kirill A."],
         title="The Space Omics and Medical Atlas (SOMA) and international astronaut biobank",
         venue="Nature", year=2024, volume="632", issue="8027", pages="1145-1154",
         kind="journal", issn="0028-0836"),
    dict(rec=62,
         authors=["Luo, Haoran", "E, Haihong", "Chen, Guanting", "Zheng, Yandan", "Wu, Xiaobao",
                  "Guo, Yikai", "Lin, Qika", "Feng, Yu", "Kuang, Zemin", "Song, Meina", "Zhu, Yifan",
                  "Tuan, Luu Anh"],
         title="HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation",
         venue="Advances in Neural Information Processing Systems", year=2025,
         volume="38", issue="", pages="152206-152234", kind="journal", issn="1049-5258"),
]

BY_REC = {r["rec"]: r for r in NEW_REFS}


def _initials(given):
    out = []
    for token in given.split():
        parts = [p for p in token.split("-") if p]
        out.append("-".join(p[0].upper() + "." for p in parts))
    return " ".join(out)


def _split_name(name):
    last, _, given = name.partition(", ")
    return last.strip(), given.strip()


def acs_authors(authors):
    text = "; ".join(f"{last}, {_initials(given)}" for last, given in map(_split_name, authors))
    return text if text.endswith(".") else text + "."


def acs_entry(rec):
    r = BY_REC[rec]
    head = f"{acs_authors(r['authors'])} {r['title']}."
    if r["kind"] == "conf":
        return f"{head} In {r['venue']}, {r['year']}; pp {r['pages']}."
    tail = f"{r['venue']} {r['year']}, {r['volume']}"
    if r["issue"]:
        tail += f" ({r['issue']})"
    if r["pages"]:
        tail += f", {r['pages']}"
    return f"{head} {tail}."


def endnote_cite(rec, timestamp="1791000000"):
    r = BY_REC[rec]
    last = _split_name(r["authors"][0])[0]
    authors = "".join(f"<author>{escape(a)}</author>" for a in r["authors"])
    record = (
        f"<record><rec-number>{rec}</rec-number>"
        f'<foreign-keys><key app="EN" db-id="{DB_ID}" timestamp="{timestamp}">{rec}</key></foreign-keys>'
        f'<ref-type name="Journal Article">17</ref-type>'
        f"<contributors><authors>{authors}</authors></contributors>"
        f"<titles><title>{escape(r['title'])}</title>"
        f"<secondary-title>{escape(r['venue'])}</secondary-title></titles>"
        f"<periodical><full-title>{escape(r['venue'])}</full-title></periodical>"
    )
    if r["pages"]:
        record += f"<pages>{r['pages']}</pages>"
    if r["volume"]:
        record += f"<volume>{r['volume']}</volume>"
    if r["issue"]:
        record += f"<number>{r['issue']}</number>"
    record += f"<dates><year>{r['year']}</year></dates>"
    if r.get("issn"):
        record += f"<isbn>{r['issn']}</isbn>"
    record += "<urls></urls></record>"
    return (f"<Cite><Author>{escape(last)}</Author><Year>{r['year']}</Year>"
            f"<RecNum>{rec}</RecNum>{record}</Cite>")


def ris_entries():
    lines = []
    for r in NEW_REFS:
        lines.append("TY  - CPAPER" if r["kind"] == "conf" else "TY  - JOUR")
        for a in r["authors"]:
            lines.append(f"AU  - {a}")
        lines.append(f"TI  - {r['title']}")
        lines.append(f"T2  - {r['venue']}")
        if r["kind"] != "conf":
            lines.append(f"JO  - {r['venue']}")
        lines.append(f"PY  - {r['year']}")
        if r["volume"]:
            lines.append(f"VL  - {r['volume']}")
        if r["issue"]:
            lines.append(f"IS  - {r['issue']}")
        if r["pages"]:
            sp, _, ep = r["pages"].partition("-")
            lines.append(f"SP  - {sp}")
            if ep:
                lines.append(f"EP  - {ep}")
        lines.append("ER  - ")
        lines.append("")
    return "\n".join(lines)

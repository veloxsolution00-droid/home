"""Build a corpus-specific 100-case RAG evaluation set.

This file contains evaluation labels only. The chatbot implementation remains
document-agnostic. Gold passage IDs were checked against the local indexed text.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evaluation" / "benchmark_50_live_20261204" / "benchmark_50.jsonl"
OUTPUT = ROOT / "evaluation" / "rag_scenarios_100_20261205.jsonl"

# Existing document-grounded cases: expected chunk IDs identify the actual
# supporting passage, rather than merely the source file.
BASE_GOLD = {
    "Q001": ["6d0b4356-de90-4a8f-9212-8182727f74a9:3"],
    "Q002": ["6d0b4356-de90-4a8f-9212-8182727f74a9:71"],
    "Q003": ["6d0b4356-de90-4a8f-9212-8182727f74a9:66"],
    "Q004": ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61"],
    "Q005": ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61"],
    "Q006": ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:28"],
    "Q007": ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:33"],
    "Q008": ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:14"],
    "Q009": ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:73"],
    "Q010": ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:61"],
    "Q011": ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:25"],
    "Q012": ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:49"],
    "Q013": ["8d94d3f3-12da-433a-ba51-6a7635e53710:40"],
    "Q014": ["8d94d3f3-12da-433a-ba51-6a7635e53710:40"],
    "Q015": ["8d94d3f3-12da-433a-ba51-6a7635e53710:40"],
    "Q016": ["fe39cbba-6051-46fb-a27a-ee0900d6c68b:16"],
    "Q017": ["fe39cbba-6051-46fb-a27a-ee0900d6c68b:16"],
    "Q018": ["dbc98f2a-e8bc-45ac-8e17-226fefd411d6:0"],
    "Q019": ["dbc98f2a-e8bc-45ac-8e17-226fefd411d6:3"],
    "Q020": ["f7f4b044-fbe3-40cd-9e86-67aa9e3a48ee:1"],
    "Q021": ["52dc2ce2-d4f0-45c3-8706-d676517faa24:2"],
    "Q022": ["52dc2ce2-d4f0-45c3-8706-d676517faa24:8"],
    "Q023": ["52dc2ce2-d4f0-45c3-8706-d676517faa24:13"],
    "Q024": ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:23"],
    "Q025": ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:45"],
    "Q026": ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:45"],
    "Q027": ["19f4230f-809f-4e6f-8f20-1b91208cf892:70"],
    "Q028": ["19f4230f-809f-4e6f-8f20-1b91208cf892:135"],
    "Q029": ["e14a078e-6514-4314-991b-b0cac20db25d:12"],
    "Q030": ["e14a078e-6514-4314-991b-b0cac20db25d:3"],
    "Q031": ["368f3115-c901-46ca-aafe-556bdc934b6e:18"],
    "Q032": ["368f3115-c901-46ca-aafe-556bdc934b6e:12"],
    "Q033": ["936c6483-ffc7-4eca-9bac-75b4bcc6eebb:4"],
    "Q034": ["936c6483-ffc7-4eca-9bac-75b4bcc6eebb:4"],
    "Q035": ["aa6470f4-145c-41a7-a082-3020306594ad:22"],
    "Q036": ["5b57bafd-ea6d-477a-8443-4bb70e346e53:158"],
    "Q037": ["0754608d-240f-4ef9-87d6-a7360b04df52:61", "0754608d-240f-4ef9-87d6-a7360b04df52:63"],
    "Q038": ["aef98def-f7d6-49f0-afc3-4f834986fa3a:4"],
    "Q039": ["f28d2833-53df-4b7c-ae93-9ad1fd91ec8e:4"],
    "Q050": [
        "c5f353e7-75dc-47ee-a126-e8a3ee7698fd:25",
        "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:33",
    ],
}

TURN_GOLD = {
    ("Q048", 0): ["5b57bafd-ea6d-477a-8443-4bb70e346e53:134"],
    ("Q048", 1): ["5b57bafd-ea6d-477a-8443-4bb70e346e53:134"],
    ("Q049", 0): ["0754608d-240f-4ef9-87d6-a7360b04df52:39"],
    ("Q049", 1): ["0754608d-240f-4ef9-87d6-a7360b04df52:63"],
}

DOC = {
    "rbi": "0AR29052026F5B979AF274E445ABB1593EB226906335.pdf",
    "pdf25": "FINAL Annual Report.pdf",
    "pdf24": "PDF Solutions 2024 Annual Report.pdf",
    "nvidia": "2026-Annual-Report-Web.pdf",
    "nasa": "nasa_systems_engineering_handbook_0.pdf",
    "transformer": "1706.03762v7.pdf",
    "who": "9789240094703-eng.pdf",
    "gep": "GEP-Jun-2026.pdf",
    "anna": "anna-karenina-leon-tolstoi.pdf",
    "don": "don-quixote-miguel-de-cervantes.pdf",
    "dracula": "dracula-bram-stoker.pdf",
    "franklin": "the-autobiography-of-benjamin-franklin-benjamin-franklin.pdf",
    "epictetus": "the-enchiridion-epictetus.pdf",
    "babylon": "the-richest-man-in-babylon-george-s-clason-874.pdf",
    "invoice": "invoice_2.pdf",
    "form": "form10-k.pdf",
}

EXTRA = [
    ("role_disambiguation", "Which role does the RBI report assign to Rohit Jain, and who is listed as Governor?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:3"], [["Deputy Governor"], ["Sanjay Malhotra"]]),
    ("entity_list", "List the four people identified as Deputy Governors in the RBI Annual Report 2025-26.", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:3"], [["Swaminathan"], ["Poonam Gupta"], ["Shirish Chandra Murmu"], ["Rohit Jain"]]),
    ("false_premise", "The RBI report calls Rohit Jain the Governor. What titles does it actually give Rohit Jain and Sanjay Malhotra?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:3"], [["Deputy Governor"], ["Governor"]]),
    ("numeric_period", "During 2025-26, how much did the MPC reduce the policy repo rate, and what stance did it maintain?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:66"], [["100 basis points", "100 bps"], ["neutral"]]),
    ("numeric_period", "As at end-March 2026, what reserves figure and import cover does the RBI report give?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:71", "6d0b4356-de90-4a8f-9212-8182727f74a9:253"], [["691.1"], ["nine months"]]),
    ("financial_comparison", "How did the RBI balance-sheet size as a share of GDP change from the prior year to end-March 2026?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:169"], [["26.4"], ["23.7"]]),
    ("numeric_conflict", "The report mentions both a repo-rate reduction and a CRR reduction during 2025-26. Give each change and keep the two measures distinct.", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:66", "6d0b4356-de90-4a8f-9212-8182727f74a9:169"], [["repo"], ["CRR"], ["100"]]),
    ("entity_date", "What date appears on the RBI Governor's letter transmitting the 2025-26 Annual Report, and who signed it?", "rbi", ["6d0b4356-de90-4a8f-9212-8182727f74a9:2"], [["May 27, 2026"], ["Sanjay Malhotra"]]),
    ("multi_document_comparison", "Compare PDF Solutions' U.S. patent counts at December 31, 2024 and December 31, 2025. Include the change.", "pdf25", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:25", "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:33"], [["128"], ["209"], ["81"]]),
    ("multi_document_comparison", "Compare PDF Solutions' worldwide employee counts for 2024 and 2025, and state the difference.", "pdf25", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:61", "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:87"], [["539"], ["600"], ["61"]]),
    ("multi_document_comparison", "Compare the reported research-and-development employee counts for PDF Solutions in 2024 and 2025.", "pdf25", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:61", "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:87"], [["189"], ["225"]]),
    ("multi_document_comparison", "Compare PDF Solutions' Asia employee counts at the ends of 2024 and 2025.", "pdf25", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:61", "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:87"], [["180"], ["197"]]),
    ("financial_comparison", "Compare customer concentration in PDF Solutions' 2024 and 2025 revenue disclosures. Include customer count and percentage for both years.", "pdf25", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:49", "abbee398-a1f4-4f6e-9cb6-192ca911b1bf:73"], [["two customers", "2 customers"], ["31%"], ["three customers", "3 customers"], ["53%"]]),
    ("exact_date_number", "How many shares of PDF Solutions common stock were outstanding on February 20, 2026?", "pdf25", ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:14"], [["39,890,709", "39890709"]]),
    ("role_disambiguation", "In the 2025 PDF Solutions annual report, who is listed as CFO and who is listed as CTO?", "pdf25", ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:87"], [["Adnan Raza"], ["Andrzej Strojwas"]]),
    ("table_geography", "For PDF Solutions at December 31, 2025, how many employees were in Asia and how many in Europe?", "pdf25", ["abbee398-a1f4-4f6e-9cb6-192ca911b1bf:87"], [["197"], ["39"]]),
    ("table_geography", "For PDF Solutions at December 31, 2024, give the employee counts in the U.S., Asia, and Europe.", "pdf24", ["c5f353e7-75dc-47ee-a126-e8a3ee7698fd:61"], [["321"], ["180"], ["38"]]),
    ("numeric_precision", "What exact fiscal 2026 revenue and diluted earnings per share does NVIDIA report?", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61"], [["215.9"], ["4.90"]]),
    ("numeric_table", "For fiscal 2026, report NVIDIA's Data Center revenue and its year-over-year growth rate.", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:28"], [["194"], ["68%", "68 percent"]]),
    ("numeric_table", "What networking revenue and sovereign AI business figure does NVIDIA give for fiscal 2026?", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:28"], [["31 billion"], ["30 billion"]]),
    ("numeric_precision", "What was NVIDIA's fiscal 2026 operating income, and by what percentage did it increase year over year?", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61"], [["130.4"], ["60%"]]),
    ("numeric_table", "What fiscal 2026 revenue and gross margin does NVIDIA report?", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61"], [["215.9"], ["71.1%"]]),
    ("cross_section_synthesis", "NVIDIA reports total revenue growth and Data Center revenue growth for fiscal 2026. Give both growth rates and identify which was higher.", "nvidia", ["bbe03dde-5b7c-47e9-b909-2ea980b4e884:61", "bbe03dde-5b7c-47e9-b909-2ea980b4e884:28"], [["65%"], ["68%"], ["Data Center"]]),
    ("multi_part", "According to NASA, how many common technical processes are required, and which numbered processes are crosscutting tools?", "nasa", ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:45"], [["17"], ["10 through 17", "10-17"]]),
    ("structured_overview", "Name the six chapters of the NASA Systems Engineering Handbook by their subject areas.", "nasa", ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:23"], [["introduction"], ["fundamentals"], ["life cycles"], ["concept to a design"], ["final product"], ["management processes"]]),
    ("scope_disambiguation", "Which three sets of processes are common technical processes in NPR 7123.1?", "nasa", ["fa6e694b-fdbd-42bb-8da8-d4361e1d4958:45"], [["system design"], ["product realization"], ["technical management"]]),
    ("numeric_structure", "How many encoder layers and decoder layers does the base Transformer use?", "transformer", ["52dc2ce2-d4f0-45c3-8706-d676517faa24:8"], [["encoder"], ["decoder"], ["6"]]),
    ("numeric_structure", "For the Transformer model described, how many attention heads are used and what is each head's key/value dimension?", "transformer", ["52dc2ce2-d4f0-45c3-8706-d676517faa24:13"], [["8"], ["64"]]),
    ("multi_hop", "Given the paper's d_model of 512 and eight attention heads, what key/value dimension does it report per head?", "transformer", ["52dc2ce2-d4f0-45c3-8706-d676517faa24:8", "52dc2ce2-d4f0-45c3-8706-d676517faa24:13"], [["512"], ["8"], ["64"]]),
    ("conceptual_retrieval", "Why does the paper say multi-head attention is beneficial compared with one attention head?", "transformer", ["52dc2ce2-d4f0-45c3-8706-d676517faa24:13"], [["representation subspaces"], ["different positions"]]),
    ("document_overview", "When did WHO begin publishing World health statistics, and how many chapters are in the 2024 edition?", "who", ["fe39cbba-6051-46fb-a27a-ee0900d6c68b:16"], [["2005"], ["four chapters", "4 chapters"]]),
    ("numeric_disambiguation", "The WHO report's summary says how many indicators have numeric SDG or global targets, and how many are on track?", "who", ["fe39cbba-6051-46fb-a27a-ee0900d6c68b:19"], [["32"], ["none", "0"]]),
    ("numeric_synthesis", "How many health indicators are included in the WHO report summary, and how many show movement in the right direction?", "who", ["fe39cbba-6051-46fb-a27a-ee0900d6c68b:19"], [["53"], ["42"]]),
    ("multi_part", "In 2025, what record clean-energy investment did GEP report, and what share of global energy investment did clean energy represent?", "gep", ["8d94d3f3-12da-433a-ba51-6a7635e53710:39", "8d94d3f3-12da-433a-ba51-6a7635e53710:40"], [["2.2 trillion"], ["two-thirds", "two thirds"]]),
    ("trend_comparison", "What share of global trade do regional trade agreements account for now, compared with their share in 1990?", "gep", ["8d94d3f3-12da-433a-ba51-6a7635e53710:40"], [["60 percent", "60%"], ["40 percent", "40%"]]),
    ("numeric_scope", "What proportion of the increase in clean-energy spending over the past five years is attributed to net fossil-fuel importers?", "gep", ["8d94d3f3-12da-433a-ba51-6a7635e53710:40"], [["70 percent", "70%"]]),
    ("trend_period", "How did clean-energy investment growth change between its 2022 peak and the 2025 estimate?", "gep", ["8d94d3f3-12da-433a-ba51-6a7635e53710:254"], [["17 percent", "17%"], ["6 percent", "6%"]]),
    ("entity_fact", "How old is Kitty when she is introduced, and who are the two serious suitors named in that passage?", "anna", ["19f4230f-809f-4e6f-8f20-1b91208cf892:135"], [["eighteen"], ["Levin"], ["Vronsky"]]),
    ("entity_numeric", "What acreage does Oblonsky say Levin has in the Karazinsky district?", "anna", ["19f4230f-809f-4e6f-8f20-1b91208cf892:70"], [["six thousand", "6000"]]),
    ("false_precision", "Does the passage give Don Quixote's age as exactly 50, or describe it as bordering on that age?", "don", ["e14a078e-6514-4314-991b-b0cac20db25d:3"], [["bordering on fifty", "bordering on 50"]]),
    ("entity_location", "What hotel was Jonathan Harker directed to in Bistritz?", "dracula", ["368f3115-c901-46ca-aafe-556bdc934b6e:18"], [["Golden Krone"]]),
    ("entity_list", "Name all four nationalities Dracula's narrator lists for Transylvania, including their regions where stated.", "dracula", ["368f3115-c901-46ca-aafe-556bdc934b6e:12"], [["Saxons"], ["Wallachs"], ["Magyars"], ["Szekelys"]]),
    ("multi_part_followup", "What was the Junto, when did it meet, and what kinds of questions did members discuss?", "franklin", ["5b57bafd-ea6d-477a-8443-4bb70e346e53:134"], [["Junto"], ["Friday"], ["Morals"], ["Politics"], ["Natural Philosophy"]]),
    ("date_precision", "On what exact date does Franklin say he married Deborah Read?", "franklin", ["5b57bafd-ea6d-477a-8443-4bb70e346e53:158"], [["September 1st, 1730", "September 1, 1730"]]),
    ("entity_relation", "Which king asked Arkad to teach Babylon's people how to acquire wealth?", "babylon", ["0754608d-240f-4ef9-87d6-a7360b04df52:61", "0754608d-240f-4ef9-87d6-a7360b04df52:63"], [["Sargon"]]),
    ("entity_list", "Which two philosophers does the Enchiridion say deservedly became divine through their conduct?", "epictetus", ["aa6470f4-145c-41a7-a082-3020306594ad:22"], [["Diogenes"], ["Heraclitus"]]),
    ("table_calculation", "For the Logitech mouse on the invoice, give the quantity, total amount, and total tax amount.", "invoice", ["f7f4b044-fbe3-40cd-9e86-67aa9e3a48ee:1", "f7f4b044-fbe3-40cd-9e86-67aa9e3a48ee:2"], [["1"], ["279.00"], ["42.56"]]),
    ("table_payment", "What payment method and invoice value are recorded on the invoice?", "invoice", ["f7f4b044-fbe3-40cd-9e86-67aa9e3a48ee:2"], [["UPI"], ["279.00"]]),
    ("legal_form_structure", "How many complete copies of the Form 10-K must be filed with the Commission, and how many additional copies may omit exhibits?", "form", ["dbc98f2a-e8bc-45ac-8e17-226fefd411d6:3"], [["three", "3"], ["five", "5"]]),
    ("numeric_precision", "What estimated average burden hours per response appears on the SEC form?", "form", ["dbc98f2a-e8bc-45ac-8e17-226fefd411d6:0"], [["1,695.20", "1695.20"]]),
]


def main() -> None:
    base = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(base) != 50 or len(EXTRA) != 50:
        raise ValueError(f"Expected 50 existing and 50 added cases, got {len(base)} and {len(EXTRA)}")
    for case in base:
        case["relevant_chunk_ids"] = BASE_GOLD.get(case["id"], [])
        case["gold_label_status"] = "corpus_passage_checked" if case["relevant_chunk_ids"] else "not_retrieval_scored"
        for index, turn in enumerate(case.get("turns") or []):
            turn["relevant_chunk_ids"] = TURN_GOLD.get((case["id"], index), [])
    added = []
    for index, (category, question, source_key, chunk_ids, answer_groups) in enumerate(EXTRA, 51):
        added.append({
            "id": f"E{index:03d}", "category": category, "scope_mode": "collection",
            "expect_status": "success", "expected_source": DOC[source_key],
            "question": question, "must_include_any": answer_groups,
            "relevant_chunk_ids": chunk_ids, "gold_label_status": "corpus_passage_checked",
        })
    dataset = base + added
    if len(dataset) != 100:
        raise ValueError(f"Expected 100 cases, got {len(dataset)}")
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dataset), encoding="utf-8")
    print(f"Wrote {len(dataset)} cases to {OUTPUT}")
    print(f"Cases with direct passage labels: {sum(bool(r.get('relevant_chunk_ids')) or any(t.get('relevant_chunk_ids') for t in r.get('turns', [])) for r in dataset)}")


if __name__ == "__main__":
    main()

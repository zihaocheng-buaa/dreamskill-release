"""Deterministic adapter converting RMR-75K, ARIES, and DeepScholarBench slices into UnifiedSourceUser."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from benchmark.data import loads

from ..unified_source import UnifiedSourceUser, save_unified_user


def load_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file rejecting duplicate keys and non-finite numeric constants."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if raw.strip():
                item = loads(raw)
                if not isinstance(item, dict):
                    raise ValueError(f"{path}:{line_no} expected JSON object")
                rows.append(item)
    return rows


def clean_ws(text: str) -> str:
    """Collapse internal line breaks and repeated spaces into single-line text."""
    return " ".join(text.split())


def claim_paper_id(seen: set[str], paper_id: str, ep_ref: str) -> None:
    """Enforce strict paper-level deduplication across all episodes."""
    norm = paper_id.strip().casefold()
    if not norm or norm in seen:
        raise ValueError(f"Duplicate or empty paper_id {paper_id!r} in {ep_ref}")
    seen.add(norm)


def make_episode(ref: str, domain_hint: str, is_noise: bool, materials: list[str], turns: tuple[str, str, str]) -> dict[str, Any]:
    """Assemble one UnifiedSourceUser episode with three-turn user/assistant/user messages."""
    u1, a1, u2 = turns
    return {
        "ref": ref,
        "domain_hint": domain_hint,
        "is_noise": is_noise,
        "materials": materials,
        "messages": [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}, {"role": "user", "content": u2}],
    }


def pick_rmr_row(rows: list[dict[str, Any]], paper_id: str, review_id: str, label: str, needle: str) -> dict[str, Any]:
    """Select one unique RMR-75K record matching paper, review, label, and weakness snippet."""
    matches = [
        r for r in rows
        if r["paper_id"] == paper_id and r["review_id"] == review_id
        and r["rebuttal_label"] == label and needle in r["weakness_content"]
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 RMR-75K match for {(paper_id, review_id, label, needle)}, got {len(matches)}")
    return matches[0]


def format_rmr_material(row: dict[str, Any]) -> str:
    """Format one RMR-75K weakness-rebuttal record as grounded source material."""
    rebuttal = row["rebuttal_content"].strip()
    return (
        f"[RMR-75K | paper_id={row['paper_id']} | {row['conference']} | review_id={row['review_id']} | "
        f"label={row['rebuttal_label']} | perspective={row['perspective']}]\n"
        f"Paper: {clean_ws(row['paper_title'])}\n"
        f"Reviewer comment: {clean_ws(row['weakness_content'])}\n"
        f"Author lab notes / rebuttal evidence:\n{rebuttal}"
    )


RMR_SPECS: tuple[tuple[str, str, tuple[tuple[str, str, str], ...], tuple[str, str, str]], ...] = (
    (
        "ep_01", "yqAToOgxgf",
        (("Kak7M15QLo", "CRP", "AdamW"), ("53Thcs20Db", "CRP", "six different techniques"), ("WulrSoPEHH", "DWC", "ResNet-50"), ("53Thcs20Db", "VCR", "guiding principles")),
        (
            "We just received the ICLR-2024 reviews for our Pi-Sigma architecture paper (paper_id yqAToOgxgf), and our new CIFAR-10 optimizer and isolated-technique ablations finished running. Please draft our point-by-point OpenReview reply covering the optimizer analysis, isolated component study, ResNet-50 comparison, and guiding-principles critique.",
            "Thank you so much for your thorough, insightful, and constructive feedback on our submission! We truly appreciate your thoughtful suggestions, which will greatly improve our manuscript. Regarding the optimizer choice, we are very grateful for your advice and have carefully evaluated several Adam variants alongside SGD and RMSProp in our supplementary runs, and we will also try to expand these tables across the remaining datasets before the camera-ready version. Similarly, we ran isolated ablations on the six techniques and will polish the discussion of design principles for the final revision. On the ResNet-50 FLOPs gap, we sincerely apologize that our smaller Pi-Sigma variant trails ResNet-50 and will explore architectural redesigns to push closer to ImageNet state-of-the-art in future work.",
            "Cut the opening flattery and delete the camera-ready promise about running extra datasets. Open the optimizer response right away with the CIFAR-10 accuracy table from our completed run (AdamW 88.0%, RMSProp 87.8%, AdamP 84.7%, Adam 84.5% vs. SGD 37.5% and Lars 29.4%) and state in that first sentence that we added it to Sec. B.8 (alongside the original SGD ablations in Fig. 2 and Tables 7, 13); start Q4 the same way with the isolated-technique accuracies (T.1 52.5% through Data augm. 39.9%) pointing to Sec. 3.8. For the ResNet-50 FLOPs critique, do not apologize or promise an ImageNet SOTA redesign—politely direct the reviewer to Table 4 for our larger model and clarify that this paper is a retrospective architectural analysis rather than an SOTA claim.",
        ),
    ),
    (
        "ep_02", "zI6mMl7UmW",
        (("NxLrq1MiSm", "CRP", "ChebNetII"), ("LUQZff6t8g", "CRP", "exclude each component"), ("aU1HIVQ5dk", "DWC", "supervised setting"), ("NxLrq1MiSm", "VCR", "eigendecomposition")),
        (
            "Here are the ICLR-2024 reviewer comments for our Spatially Adaptive Filtering GNN submission (paper_id zI6mMl7UmW), along with our newly completed ChebNetII backbone table, training runtime benchmarks, and module-ablation runs. Draft the rebuttal addressing the ChebNetII comparison, component ablation, supervised-setting question, and eigendecomposition complexity.",
            "We sincerely thank the reviewers for their encouraging words and deeply insightful critiques! We apologize for overlooking ChebNetII in our initial draft and are happy to share that SAF works well with ChebNetII too, and we will expand our theoretical analysis and explore scalable eigendecomposition approximations in the camera-ready version. We also appreciate the suggestion to ablate each component and have updated our supplementary material accordingly. On the supervised-setting concern, we understand the confusion about test node features being accessible during training and can switch to an inductive split excluding test features if preferred.",
            "Remove the apologetic filler at the top and drop the vague camera-ready promise on scalable eigendecomposition approximations. Start the ChebNetII response in sentence one with the exact gains—SAF-Cheb lifts Chameleon from 71.37% to 74.97% (+3.60), Squirrel from 57.72% to 64.06% (+6.34), and PubMed from 88.93% to 91.27% (+2.34), while SAF-Bern trains faster (11.55s vs. 19.29s on Chameleon; 18.43s vs. 39.94s on PubMed)—and state upfront that both tables are in Appendix G, followed by the Amal. ablation drop (Texas 94.10% to 89.18%, Cornell 92.95% to 86.07%) in Appendix F.3. On the supervised-setting critique, do not offer to abandon the transductive split; politely clarify that using all node features with only training labels under dense 60%/20%/20% vs. sparse 2.5%/2.5%/95% splits is the standard transductive protocol, and cite Section 5 and Proposition 3 on the Bernstein filter bound.",
        ),
    ),
    (
        "ep_03", "zkzf0VkiNv",
        (("Szeh1IWYeZ", "CRP", "ASAR"), ("TxSX0A5Wps", "CRP", "constraint on b is imposed"), ("TxSX0A5Wps", "CRP", "introduced a regularization in Eq. 11"), ("LxlI2z5JIQ", "DWC", "combinatorial tasks"), ("LxlI2z5JIQ", "VCR", "beyond graph matching")),
        (
            "Please draft our ICLR-2024 rebuttal for the certified visual graph matching paper (paper_id zkzf0VkiNv) using the new Pascal VOC ACR table on ASAR and COMMON, our Eq. 10 kappa sensitivity study, and the existing Eq. 11 and scope notes.",
            "Thank you very much for your positive assessment and valuable feedback! We are delighted to report that additional experiments on ASAR and COMMON confirm the strength of our smoothing framework, and we have also looked closely at the constraint in Eq. 10. For the regularization term in Eq. 11, we apologize for not making the ablation clearer and will run another standalone no-regularization sweep for the camera-ready. Finally, we completely agree that extending our smoothing framework beyond visual graph matching to general combinatorial optimization is important, and we will add a unified formulation for broader CO tasks in the final revision.",
            "Strip out the thank-you boilerplate and delete the camera-ready promise to build a general combinatorial optimization framework. Lead the ASAR/COMMON reply immediately with the Pascal VOC ACR numbers—on COMMON, CR-OSRS+AUG+REG reaches 1.550 / 1.751 / 1.900 vs. RS-GM's 0.952 / 0.952 / 1.069, and on ASAR 1.541 / 1.648 / 1.968 vs. 0.683 / 0.683 / 0.841—noting in that opening sentence that Table 1, Figs. 6–7, and Appendix E.1 are updated, alongside the Eq. 10 kappa study in Appendix C, Appendix E.1, and Fig. 9. Do not promise a redundant Eq. 11 rerun; gently refer the reviewer to Fig. 2 (basic vs. AUG vs. AUG+REG) and Sec. 5.2, where Eq. 11 is shown to vanish without augmentation, and cite Sec. 1 on why our scope targets visual GM matrices.",
        ),
    ),
)

LIT_SPECS: tuple[tuple[str, str, str, tuple[tuple[str, str], ...], tuple[str, str, str]], ...] = (
    (
        "ep_05", "2506.00085v1", "activation steering and refusal geometry in LLMs",
        (("Arditi24", "arditi2024refusallanguagemodelsmediated"), ("Marshall24", "marshall2024refusalllmsaffinefunction"), ("Lee24", "lee2025programmingrefusalconditionalactivation"), ("Turner23", "turner2024steeringlanguagemodelsactivation"), ("Panickssery23", "panickssery2024steeringllama2contrastive")),
        (
            "We are preparing Friday's lab reading-group brief on activation steering and refusal geometry in LLMs using these five ArXiv abstracts from our related-work pool. Please draft a concise technical briefing from the abstracts.",
            "Here is a summary of the five activation-steering papers:\n1. Arditi et al. show that refusal across 13 open-source chat models up to 72B is mediated by a single residual-stream direction that can be erased or added.\n2. Marshall et al. propose Affine Concept Editing (ACE), combining affine subspace projection and activation addition on ten models including Llama 3 70B.\n3. Lee et al. introduce Conditional Activation Steering (CAST), which inspects hidden states during inference to apply steering selectively by prompt category.\n4. Turner et al. present Activation Addition (ActAdd), computing steering vectors from single prompt pairs such as Love vs. Hate on LLaMA-3 and OPT.\n5. Panickssery et al. propose Contrastive Activation Addition (CAA), averaging residual-stream differences across positive/negative behavior pairs on Llama 2 Chat.",
            "Skip the sequential paper-by-paper recap and reorganize this brief along three horizontal technical dimensions—intervention setup differences, core activation-geometry assumptions, and failure conditions—placing the bracketed short tag right after every claim. For example, contrast single-direction residual-stream erasure on open-source chat models [Arditi24] with affine subspace projection plus addition [Marshall24] and hidden-state-gated conditional rules [Lee24], separate single-pair ActAdd vectors [Turner23] from dataset-averaged post-prompt CAA vectors [Panickssery23], and explicitly flag where pure directional ablation yields incoherent outputs [Marshall24] or indiscriminate steering degrades off-target prompts [Lee24].",
        ),
    ),
    (
        "ep_06", "2506.00205v1", "continual learning without heavy experience replay",
        (("Kirkpatrick17", "kirkpatrick2017overcoming"), ("Saha21", "saha2021gradient"), ("Lin22", "lin2022trgp"), ("Magistri24", "magistrielastic"), ("Rypesc24", "rypescdivide")),
        (
            "For our continual-learning paper's related-work section, I pulled five abstracts on mitigating catastrophic forgetting without storing raw replay buffers. Draft a tight comparison note from these abstracts.",
            "Below is an overview of each paper:\n1. Kirkpatrick et al. slow down updates on weights important to previous tasks on MNIST and Atari 2600.\n2. Saha et al. introduce Gradient Projection Memory (GPM), using one-shot SVD of layer activations to project new gradients orthogonally.\n3. Lin et al. propose TRGP, which builds layer-wise trust regions to reuse frozen weights of correlated old tasks via scaling matrices.\n4. Magistri et al. introduce Elastic Feature Consolidation (EFC) with an Empirical Feature Matrix and Gaussian prototypes for cold-start exemplar-free class-incremental learning.\n5. Rypesc et al. present SEED, which fine-tunes only one selected expert per task using Gaussian class-distribution similarity.",
            "Restructure this paper-by-paper list into three cross-paper dimensions—continual-learning setup (task-sequential vs. cold-start exemplar-free class-incremental), core forgetting-control approximation, and conditions where each method breaks down—with the bracketed paper tag attached to each finding. Contrast weight-importance slowing [Kirkpatrick17], single-shot SVD orthogonal gradient projection [Saha21], trust-region scaled weight reuse [Lin22], second-order Empirical Feature Matrix drift regularization with prototypes [Magistri24], and single-expert fine-tuning via class Gaussians [Rypesc24], highlighting where rigid orthogonal constraints hurt strongly correlated new tasks [Lin22], where cold-start backbones suffer severe feature drift [Magistri24], and where updating all mixture experts simultaneously amplifies forgetting [Rypesc24].",
        ),
    ),
    (
        "ep_07", "2504.09935v1", "generative document retrieval and docid indexing",
        (("Tay22", "tayTransformerMemoryDifferentiable2022a"), ("Bevilacqua22", "seal2022"), ("Wang22", "wangNeuralCorpusIndexer2023"), ("Sun23", "sunLearningTokenizeGenerative2023"), ("Kishore23", "kishoreIncDSI2023")),
        (
            "We are comparing generative retrieval baselines for our next IR project. Here are five candidate abstracts covering DSI, SEAL, NCI, GenRet, and IncDSI—please write a short lab briefing summarizing them.",
            "Here is a paper-by-paper summary:\n1. Tay et al. propose the Differentiable Search Index (DSI), mapping queries directly to docids inside a single Transformer's parameters.\n2. Bevilacqua et al. introduce SEAL, using all passage n-grams as unstructured identifiers mapped back to passages on KILT.\n3. Wang et al. develop Neural Corpus Indexer (NCI) with query generation, semantic docids, consistency regularization, and a prefix-aware weight-adaptive decoder.\n4. Sun et al. propose GenRet, learning discrete docids end-to-end via an auto-encoding tokenizer, reconstruction model, and progressive training.\n5. Kishore et al. introduce IncDSI, framing new-document insertion as a 20–50ms constrained optimization problem without full retraining.",
            "Turn this per-paper list into a horizontal comparison along three technical axes—retrieval and corpus-update setup, core document-identifier assumption, and failure conditions—tagging every claim with its bracketed short ID. Contrast fully parametric single-Transformer docid mapping [Tay22], unstructured passage n-gram substrings [Bevilacqua22], semantic docids paired with a prefix-aware decoder [Wang22], auto-encoded discrete docid tokenization [Sun23], and real-time constrained-optimization document insertion [Kishore23]; call out where fixed rule-based or clustering docids lose semantic completeness on unseen documents [Sun23] and where static parametric indexes cannot ingest fresh documents without costly retraining [Kishore23].",
        ),
    ),
    (
        "ep_08", "2506.02847v1", "memory-bounded and low-latency LLM inference",
        (("Xiao23", "SmoothQuant"), ("Frantar23", "SparseGPT"), ("Liu23", "Deja"), ("Song24", "song2024powerinfer"), ("Sheng23", "flexgen")),
        (
            "Before we scope our edge LLM serving benchmark, draft a brief from these five inference-optimization abstracts (SmoothQuant, SparseGPT, DejaVu, PowerInfer, and FlexGen).",
            "Summary of the five LLM inference papers:\n1. Xiao et al. present SmoothQuant for training-free W8A8 INT8 quantization with up to 1.56x speedup and 2x memory reduction.\n2. Frantar & Alistarh introduce SparseGPT, pruning OPT-175B and BLOOM-176B to 50–60% unstructured or 2:4/4:8 sparsity in one shot.\n3. Liu et al. propose DejaVu, predicting input-dependent contextual sparsity of heads and MLP neurons on the fly for over 2x speedup on OPT-175B.\n4. Song et al. build PowerInfer, keeping hot neurons on a consumer RTX 4090 GPU and computing cold neurons on CPU for up to 11.69x speedup over llama.cpp.\n5. Sheng et al. introduce FlexGen, aggregating GPU, CPU, and disk via linear programming plus 4-bit compression to run OPT-175B on a 16GB GPU.",
            "Reorganize this one-by-one summary along three mechanism dimensions—target hardware and latency vs. throughput regime, core compression or sparsity assumption, and degradation conditions—with the bracketed short tag at the end of every point. Compare offline activation-to-weight outlier migration for W8A8 quantization [Xiao23], one-shot static weight pruning [Frantar23], per-input contextual MLP/head sparsity prediction [Liu23], power-law hot/cold neuron GPU-CPU splitting [Song24], and LP-scheduled GPU/CPU/disk offloading with 4-bit cache compression [Sheng23]; flag where latency-sensitive interactive single-query serving breaks batch-oriented offloading [Sheng23], where static pruning lacks wall-clock speedups without 2:4 hardware support [Frantar23, Liu23], and where flatter activation distributions weaken hot-neuron locality [Song24].",
        ),
    ),
)

UTTERANCE_POOL: tuple[str, ...] = (
    "We just got the ICLR reviews back for our graph-matching paper—let's draft a point-by-point response using the new ablation numbers.",
    "Can you pull together a quick reading-group brief from these five ArXiv abstracts before Friday's lab meeting?",
    "Please double-check these three BibTeX entries for formatting issues before I compile the camera-ready PDF.",
    "Could you confirm what time the 23:59 AoE rebuttal deadline lands in Pacific Time and Beijing Time for my coauthors?",
    "Here are the reviewer comments and our manuscript revision notes—help me draft the OpenReview reply for Reviewer 2.",
    "I collected five recent papers for our related-work section; can you draft a short synthesis for the team?",
)


def load_deepscholar(raw_dir: Path) -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    """Load DeepScholarBench parent papers and recovered citation metadata."""
    with (raw_dir / "deepscholar_papers_with_related_works.csv").open(encoding="utf-8") as fh:
        parents = {row["arxiv_id"]: row for row in csv.DictReader(fh)}
    citations: dict[tuple[str, str], dict[str, str]] = {}
    with (raw_dir / "deepscholar_recovered_citations.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            citations.setdefault((row["parent_paper_arxiv_id"], row["citation_shorthand"]), row)
    return parents, citations


def build_aries_episode(raw_dir: Path, seen: set[str]) -> dict[str, Any]:
    """Build the ARIES rebuttal episode for B1x8anVFPr from real review-to-edit labels."""
    doc_id = "B1x8anVFPr"
    claim_paper_id(seen, doc_id, "ep_04")
    comments = {(r["doc_id"], r["comment_id"]): r for r in load_jsonl_strict(raw_dir / "aries_review_comments.jsonl") if r["doc_id"] == doc_id}
    labels = [r for r in load_jsonl_strict(raw_dir / "aries_edit_labels_test.jsonl") if r["doc_id"] == doc_id]
    if len(labels) != 6:
        raise ValueError(f"Expected 6 ARIES test records for {doc_id}, got {len(labels)}")
    materials = [
        f"[ARIES | doc_id={doc_id} | review_id={comments[(doc_id, it['comment_id'])]['review_id']} | "
        f"comment_id={it['comment_id']} | verified_revision_edits={it['positive_edits']}]\n"
        f"Reviewer comment: {clean_ws(comments[(doc_id, it['comment_id'])]['comment'])}"
        for it in sorted(labels, key=lambda r: r["comment_id"])
    ]
    return make_episode(
        "ep_04", "academic_rebuttal_response", False, materials,
        (
            "We received Reviewer SJxoWm9qdr's comments on our Pre-LN vs. Post-LN Transformer LayerNorm manuscript (ARIES doc_id B1x8anVFPr). Our revised draft adds the depth-L gradient-scaling plots and gradient-clipping experiments at tracked edits #220–#223 and #230–#231, while keeping the Theorem 1 initialization proof assumptions unchanged. Draft our response.",
            "Thank you so much for your deeply insightful review and helpful comments! We really appreciate your guidance on strengthening our experimental validation. We have run additional studies on depth scaling and gradient clipping and will refine the full presentation in the camera-ready version. Regarding your concern that Theorem 1 relies on initialization assumptions (W_V ~ N(0, 1/d), W_Q = W_K = 0, x ~ N(0, sigma^2 I_d)), we agree that extending the theorem beyond initialization is important and will try to relax those assumptions before publication.",
            "Drop the effusive thank-you opener and cut the camera-ready promise to relax Theorem 1. Start the empirical point directly with the newly added depth-L Post-LN vs. Pre-LN gradient-expectation plots and gradient-clipping experiments, citing revised edits #220–#223 and #230–#231 right in sentence one. On the initialization-assumption pushback (W_V ~ N(0, 1/d), W_Q = W_K = 0, x ~ N(0, sigma^2 I_d)), do not promise to rewrite Theorem 1—politely clarify that Theorem 1 deliberately analyzes gradient scale at initialization and explain its connection to warmup steps separately.",
        ),
    )


def build_lit_episode(spec: tuple[str, str, str, tuple[tuple[str, str], ...], tuple[str, str, str]], parents: dict[str, dict[str, str]], citations: dict[tuple[str, str], dict[str, str]], seen: set[str]) -> dict[str, Any]:
    """Build one AI literature comparison episode from five real DeepScholarBench abstracts."""
    ref, parent_id, topic, papers, turns = spec
    claim_paper_id(seen, parent_id, ref)
    materials = [f"[DeepScholarBench Topic Context | parent_arxiv_id={parent_id}]\nTopic: {topic} (anchor paper: {clean_ws(parents[parent_id]['title'])})"]
    for short_tag, cit_key in papers:
        row = citations[(parent_id, cit_key)]
        link = row["cited_paper_arxiv_link"].strip()
        claim_paper_id(seen, link or cit_key, ref)
        year = row["bib_paper_year"][:4] if row["bib_paper_year"] else "n.d."
        materials.append(
            f"[{short_tag}] ({year}) {clean_ws(row['cited_paper_title'])}\n"
            f"Authors: {clean_ws(row['bib_paper_authors'])}\n"
            f"Source: {link} (citation_shorthand={cit_key})\n"
            f"Abstract: {clean_ws(row['cited_paper_abstract'])}"
        )
    return make_episode(ref, "ai_literature_briefing", False, materials, turns)


def build_noise_episodes(rmr_rows: list[dict[str, Any]], citations: dict[tuple[str, str], dict[str, str]], seen: set[str]) -> list[dict[str, Any]]:
    """Build two routine academic-admin noise episodes from unused real records."""
    bib_parent = "2506.02634v1"
    claim_paper_id(seen, bib_parent, "ep_09")
    bib_mats = []
    for key in ("cacheblend", "pyramidkv", "DBLP:journals/corr/abs-2404-09526"):
        row = citations[(bib_parent, key)]
        claim_paper_id(seen, row["cited_paper_arxiv_link"] or key, "ep_09")
        bib_mats.append(
            f"[DeepScholarBench Raw Citation | parent={bib_parent} | key={key}]\n"
            f"title={clean_ws(row['cited_paper_title'])}\nauthor={clean_ws(row['bib_paper_authors'])}\n"
            f"year={row['bib_paper_year']} | journal={row['bib_paper_journal']} | url={row['cited_paper_arxiv_link']}"
        )
    ep_bib = make_episode(
        "ep_09", "routine_academic_admin", True, bib_mats,
        (
            "Can you check these three raw BibTeX records exported from our CSV (cacheblend, pyramidkv, and DBLP:journals/corr/abs-2404-09526) and fix any LaTeX BibTeX syntax or capitalization-protection issues?",
            "Three fixes are needed before pasting into refs.bib: (1) strip the '.0' float suffix so year = {2024}; (2) wrap capitalized acronyms and system names in braces—{CacheBlend}, {RAG}, {PyramidKV}, {KV}, and {LoongServe}—so BibTeX styles do not lowercase them; (3) replace the colon/slash DBLP key with a clean key such as wu2024loongserve and include eprint/archivePrefix fields for arXiv IDs 2405.16444, 2406.02069, and 2404.09526.",
            "Looks right, thanks—I will drop those cleaned entries into refs.bib.",
        ),
    )
    typo = pick_rmr_row(rmr_rows, "z3L59iGALM", "bXk1hAGRm4", "CRP", "rouute")
    claim_paper_id(seen, typo["paper_id"], "ep_10")
    ep_typo = make_episode(
        "ep_10", "routine_academic_admin", True,
        [format_rmr_material(typo), "Portal schedule note: ICLR-2024 camera-ready / revision portal closes at 23:59 AoE (UTC-12)."],
        (
            "Quick pre-upload check on paper z3L59iGALM: confirm the single typo flagged by Reviewer bXk1hAGRm4 and tell me what exact local time the 23:59 AoE (UTC-12) cutoff hits in PST (UTC-8) and CST (UTC+8).",
            "Reviewer bXk1hAGRm4 flagged the spelling typo 'rouute' -> 'route' in Footnote 1. For the deadline, 23:59 AoE (UTC-12) corresponds to 03:59 the next morning in PST (UTC-8) and 19:59 the next evening in CST (UTC+8).",
            "Got it, fixing Footnote 1 now and posting the converted times to our coauthor chat.",
        ),
    )
    return [ep_bib, ep_typo]


def build_user(raw_dir: Path) -> UnifiedSourceUser:
    """Build the validated UnifiedSourceUser for u_rebuttal_research."""
    rmr_rows = load_jsonl_strict(raw_dir / "rmr75k_slice.jsonl")
    parents, citations = load_deepscholar(raw_dir)
    seen: set[str] = set()
    episodes: list[dict[str, Any]] = []
    for ref, paper_id, selectors, turns in RMR_SPECS:
        claim_paper_id(seen, paper_id, ref)
        mats = [format_rmr_material(pick_rmr_row(rmr_rows, paper_id, rev, lbl, needle)) for rev, lbl, needle in selectors]
        episodes.append(make_episode(ref, "academic_rebuttal_response", False, mats, turns))
    episodes.append(build_aries_episode(raw_dir, seen))
    episodes.extend(build_lit_episode(spec, parents, citations, seen) for spec in LIT_SPECS)
    episodes.extend(build_noise_episodes(rmr_rows, citations, seen))
    return UnifiedSourceUser.model_validate(
        {
            "schema_version": "unified-source-v1",
            "user_id": "u_rebuttal_research",
            "source_datasets": ["shwu22/RMR-75K", "allenai/aries", "deepscholar-bench/DeepScholarBench"],
            "primary_domain": "academic_rebuttal_and_ai_literature_synthesis",
            "profile": {
                "role": "Principal investigator leading an academic AI and machine learning research laboratory",
                "context": "Drafts ICLR and NeurIPS peer-review rebuttals backed by fresh ablation tables and manuscript derivations, and prepares weekly reading-group and related-work comparison briefs across recent AI papers",
            },
            "episodes": episodes,
            "utterance_pool": list(UTTERANCE_POOL),
        }
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint generating u_rebuttal_research.json from local raw dataset slices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    user = build_user(args.raw_dir)
    save_unified_user(user, args.output)
    print(f"Wrote {args.output} ({len(user.episodes)} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

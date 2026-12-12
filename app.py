"""
SmartBank Academy — Smart Banking Knowledge Certification Platform
==================================================================
Single-file Streamlit build. Runs fully offline: no API keys, no network calls.

Reference architecture: FastAPI + PostgreSQL + React + local LLM/embeddings (RAG).
This deliverable ships the same workflow on Streamlit + SQLite with an honest
offline engine: TF-IDF sparse embeddings for retrieval and a deterministic,
seeded template generator standing in for a local LLM. Every explanation is
grounded in an approved source chunk with a citation and a live similarity score.

IMPORTANT: practice scores and platform credentials are NOT officially
recognized banking qualifications. All content is synthetic.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import os
import random
import re
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(
    page_title="SmartBank Academy — Banking Knowledge Certification",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Palette — "vault & ledger": ink navy fields, gold dominant, teal/violet accents
# ----------------------------------------------------------------------------
INK = "#0A101F"; PANEL = "#101A2E"; PANEL2 = "#152238"; LINE = "#26385A"
TEXT = "#EAF0FA"; MUTED = "#93A4BF"
GOLD = "#E8B44C"; GOLD2 = "#B07E24"; TEAL = "#35C4C8"; CYAN = "#4CC9F0"
GREEN = "#34D399"; RED = "#F0566A"; VIOLET = "#9D8CFF"; AMBER = "#F5A524"
ORANGE = "#FF8A4C"; PINK = "#F472B6"
CHART8 = [GOLD, TEAL, VIOLET, GREEN, CYAN, ORANGE, PINK, RED]

DB_PATH = Path(__file__).resolve().parent / "bankcert_demo.db" if "__file__" in globals() else Path.cwd() / "bankcert_demo.db"
RUN_SEED = 20261212
LIVE_RNG = random.Random(RUN_SEED)
EXAM_MINUTES = 12
PASS_MARK = 80.0
INSTRUCTOR = "Instructor (you)"
SEED_REVIEWER = "Dr. A. Rahman (seed instructor)"
DISCLAIMER = ("Practice environment · synthetic content. Practice scores and platform credentials "
              "are <b>not officially recognized banking qualifications</b>.")

PAGES = ["Live Overview", "Learning Library", "Topics & Coverage", "Question Factory",
         "Adaptive Practice", "Progress & Analytics", "Instructor Review", "Certification"]
PAGE_ICONS = {"Live Overview": "🏠", "Learning Library": "📚", "Topics & Coverage": "🧭",
              "Question Factory": "🛠️", "Adaptive Practice": "🎯", "Progress & Analytics": "📈",
              "Instructor Review": "🧑‍🏫", "Certification": "🎓"}

# ----------------------------------------------------------------------------
# Curated topic taxonomy (keyword extractor targets)
# ----------------------------------------------------------------------------
TOPICS: list[dict[str, Any]] = [
    dict(id="aml", name="AML & KYC", short="AML", category="Financial Crime", hue=GOLD,
         desc="Customer due diligence, sanctions screening and suspicious activity reporting.",
         keywords=["customer due diligence", "enhanced due diligence", "politically exposed",
                   "beneficial owner", "suspicious activity", "tipping off", "sanctions",
                   "placement", "layering", "structuring"]),
    dict(id="cap", name="Capital Adequacy", short="Capital", category="Prudential", hue=TEAL,
         desc="Basel III minimum ratios, buffers, RWA and leverage.",
         keywords=["CET1", "Basel III", "risk-weighted assets", "capital conservation buffer",
                   "countercyclical", "leverage ratio", "Tier 1", "payout restrictions", "ICAAP"]),
    dict(id="crd", name="Credit Risk", short="Credit", category="Lending", hue=VIOLET,
         desc="Underwriting standards, expected loss and IFRS 9 staging.",
         keywords=["debt-to-income", "loan-to-value", "mortgage insurance", "expected loss",
                   "probability of default", "loss given default", "exposure at default",
                   "IFRS 9", "Stage 2", "Stage 3", "days past due", "NPL"]),
    dict(id="liq", name="Liquidity Risk", short="Liquidity", category="Treasury", hue=GREEN,
         desc="LCR, NSFR, HQLA composition and contingency funding.",
         keywords=["LCR", "NSFR", "HQLA", "net cash outflows", "Level 2", "one-year horizon",
                   "funding concentration", "ALCO", "contingency funding"]),
    dict(id="pay", name="Payments & Fraud", short="Payments", category="Operations", hue=CYAN,
         desc="Payment rails, chargebacks, authentication and scam liability.",
         keywords=["wire", "ACH", "ISO 20022", "chargeback", "provisional credit",
                   "3-D Secure", "card-not-present", "authorized push payment", "settlement",
                   "irrevocable"]),
    dict(id="con", name="Consumer Protection", short="Conduct", category="Conduct", hue=ORANGE,
         desc="Fair lending, disclosures, UDAAP and complaint handling.",
         keywords=["ECOA", "adverse action", "APR", "APY", "UDAAP", "complaint",
                   "suitability", "vulnerable customers", "discrimination", "disclosure"]),
    dict(id="ops", name="Operational Risk", short="OpRisk", category="Resilience", hue=PINK,
         desc="RCSA, continuity objectives, third parties and incident response.",
         keywords=["RCSA", "self-assessment", "key risk indicator", "recovery time objective",
                   "recovery point objective", "third-party", "exit plans", "Sev1",
                   "post-incident", "outsourcing"]),
    dict(id="dep", name="Retail Deposits", short="Deposits", category="Products", hue=RED,
         desc="Deposit products, guarantee coverage and interest accrual.",
         keywords=["term deposit", "early withdrawal", "deposit guarantee", "per depositor",
                   "co-owner", "APY", "monthly compounding", "dormancy", "escheatment",
                   "daily balance"]),
]
TOPIC_BY_ID = {t["id"]: t for t in TOPICS}
BLUEPRINT = {"aml": 2, "cap": 2, "crd": 2, "liq": 1, "pay": 2, "con": 1, "ops": 1, "dep": 1}

PERSONAS = [
    ("L-amara", "Amara Okafor", "Risk analyst trainee", 1.35, 0.95),
    ("L-liam", "Liam Chen", "Payments operations associate", 1.05, 0.85),
    ("L-sofia", "Sofia Reyes", "Branch advisor", 0.75, 0.80),
    ("L-noah", "Noah Patel", "Credit intern", 0.35, 0.70),
    ("L-emma", "Emma Fischer", "Compliance graduate", 0.95, 0.75),
    ("L-yusuf", "Yusuf Al-Amin", "Treasury analyst", 0.85, 0.65),
    ("L-grace", "Grace Kim", "Contact-team lead", 0.55, 0.90),
]
YOU_THETA = {"aml": 1.1, "cap": 0.9, "crd": 0.7, "liq": 0.5, "pay": 1.0, "con": 0.8, "ops": 0.6, "dep": 1.2}

# ----------------------------------------------------------------------------
# Synthetic approved learning corpus (8 documents × 4 sections)
# ----------------------------------------------------------------------------
DOCS: list[dict[str, Any]] = [
    dict(code="SB-AML-101", title="Financial Crime: AML & KYC Foundations", version="v2.3",
         owner="Financial Crime Training", approver="Head of Financial Crime Training", sections=[
        ("Customer due diligence",
         "Customer due diligence (CDD) must identify and verify the customer before an account is opened, "
         "and monitoring continues throughout the relationship. Enhanced due diligence is mandatory for "
         "politically exposed persons and customers from high-risk jurisdictions, adding source-of-wealth "
         "checks and senior-manager sign-off. Beneficial owners are natural persons holding 25% or more of "
         "shares or voting rights, and each must be verified. Simplified diligence is permitted only for "
         "products explicitly listed as low risk by the financial crime committee."),
        ("Suspicious activity reporting",
         "Staff escalate unusual behaviour to the Money Laundering Reporting Officer with supporting evidence. "
         "A suspicious activity report must be filed within 30 calendar days of internal detection, and sooner "
         "where funds are still moving. Tipping off the customer about a report, or about an investigation, is "
         "strictly prohibited and is a disciplinary offence. Structuring cash below reporting thresholds, rapid "
         "pass-through of funds and unexplained round-sum wires are classic escalation triggers."),
        ("Sanctions screening",
         "Customers and payments are screened at onboarding and re-screened daily against consolidated sanctions "
         "lists. Potential matches scored at or above 85% by the fuzzy engine enter the analyst review queue with "
         "the matched fields highlighted. Confirmed true matches are frozen immediately and reported to the "
         "authority within 24 hours. False positives are documented with the discounting rationale so the audit "
         "trail shows why a match was released."),
        ("Laundering stages and red flags",
         "Placement is the initial entry of illicit funds into the financial system, for example cash deposits "
         "split across branches. Layering obscures origin through transfers between accounts, institutions and "
         "jurisdictions. Integration returns the funds to the launderer as apparently legitimate wealth, such as "
         "property purchases or loan repayments. Red flags include mule-account patterns, dormancy followed by "
         "sudden volume, and customers indifferent to fees or interest.")]),
    dict(code="SB-CAP-201", title="Basel III Capital Adequacy", version="v3.1",
         owner="Prudential Policy Training", approver="Chief Risk Officer", sections=[
        ("Basel III minimum ratios",
         "Basel III sets a minimum CET1 ratio of 4.5% of risk-weighted assets, a Tier 1 minimum of 6%, and a "
         "total capital minimum of 8%. The capital conservation buffer adds 2.5% of CET1, producing an effective "
         "CET1 requirement of 7.0% and an effective total capital requirement of 10.5%. A countercyclical buffer "
         "of 0–2.5% may be activated by the national authority when credit growth is excessive."),
        ("Computing capital ratios",
         "The CET1 ratio is computed as CET1 capital divided by risk-weighted assets, expressed as a percentage. "
         "Risk-weighted assets aggregate credit, market and operational risk exposures using prescribed weights "
         "and models. The leverage ratio is a non-risk-based backstop: Tier 1 capital divided by total exposure, "
         "with a minimum of 3%. Because it ignores risk weights, it constrains balance-sheet growth even when "
         "risk-weighted density is low."),
        ("Buffer usage and payout restrictions",
         "Breaching the conservation buffer triggers automatic restrictions on dividends, share buybacks and "
         "discretionary bonuses, scaled to the size of the shortfall. The buffer is designed to be usable in "
         "stress so banks can absorb losses while continuing to lend. Supervisors expect a recovery plan that "
         "restores buffers within a credible horizon rather than immediate deleveraging that amplifies a downturn."),
        ("Capital planning and stress testing",
         "The internal capital adequacy assessment process (ICAAP) links strategy, risk appetite and capital "
         "planning. Severe-but-plausible stress scenarios project losses, revenue compression and RWA inflation "
         "over a multi-year horizon. Management maintains an internal buffer of 100–150 basis points above "
         "regulatory minima so that routine volatility does not force payout restrictions.")]),
    dict(code="SB-CRD-210", title="Credit Risk and Underwriting", version="v2.0",
         owner="Credit Academy", approver="Head of Credit Policy", sections=[
        ("Underwriting standards",
         "Assessment follows capacity, character and collateral. A debt-to-income above 43% is outside policy, "
         "and the target DTI at origination is at or below 36%. A loan-to-value above 80% requires mortgage "
         "insurance or additional collateral. Income must be verified with independent evidence, and revolving "
         "debt is stress-tested at a higher rate before affordability is confirmed."),
        ("Expected loss",
         "Expected loss is the product of probability of default, loss given default and exposure at default: "
         "EL = PD × LGD × EAD. PD is a through-the-cycle estimate calibrated to long-run default experience; "
         "LGD reflects recoveries, collateral and cure rates; EAD includes drawn balances plus expected drawdown "
         "of committed lines. Pricing must cover expected loss, funding cost, capital cost and operating cost."),
        ("IFRS 9 staging",
         "Stage 1 carries 12-month expected credit losses for performing exposures. More than 30 days past due "
         "creates a rebuttable presumption of a significant increase in credit risk and moves the exposure to "
         "Stage 2 with lifetime losses. Being 90 days past due is treated as default and moves the exposure to "
         "Stage 3, where interest revenue is calculated on the net carrying amount. Cures require a probation "
         "period of consistent payment behaviour."),
        ("NPL monitoring and provisioning",
         "The NPL ratio is non-performing loans divided by gross loans; the coverage ratio is provisions divided "
         "by NPLs. Forbearance and restructured loans are flagged and monitored separately so that headline "
         "asset quality is not flattered by re-ageing. Vintage curves and roll-rate analysis give early warning "
         "of underwriting drift long before delinquency peaks.")]),
    dict(code="SB-LIQ-220", title="Liquidity Risk: LCR and NSFR", version="v1.8",
         owner="Treasury Academy", approver="Group Treasurer", sections=[
        ("Liquidity coverage ratio",
         "The LCR equals high-quality liquid assets divided by net cash outflows over a 30-day stress horizon "
         "and must be at least 100%. Level 1 assets such as central bank reserves and top-rated sovereigns count "
         "without a haircut. Level 2 assets are capped at 40% of the HQLA stock and attract haircuts, so a "
         "buffer built from lower-quality paper is both smaller and less reliable in stress."),
        ("Net stable funding ratio",
         "The NSFR divides available stable funding by required stable funding over a one-year horizon and must "
         "be at least 100%. Equity and long-dated debt receive full stable-funding credit; retail deposits are "
         "largely stable; short-dated wholesale funding receives little or none. Illiquid assets such as "
         "long-dated loans drive required stable funding, discouraging maturity mismatch."),
        ("Early warning indicators",
         "Treasury monitors funding concentration daily: deposits from the top-10 depositors should not exceed "
         "20% of total funding. Other indicators include rollover rates on wholesale maturities, collateral "
         "availability, currency mismatches and intraday liquidity usage. Amber thresholds trigger ALCO "
         "notification; red thresholds activate the contingency funding plan."),
        ("Contingency funding plan",
         "The plan defines stress tiers, the collateral ladder, central bank facility eligibility and a "
         "communication script for depositors and counterparties. Escalation runs from Treasury dealer to "
         "Treasurer to ALCO within defined minutes. Playbooks are rehearsed in live-fire exercises so that "
         "collateral mobilisation is measured in practice, not assumed on paper.")]),
    dict(code="SB-PAY-230", title="Payment Systems and Fraud Controls", version="v2.2",
         owner="Payments Training", approver="Head of Payments", sections=[
        ("Payment rails",
         "Wire transfers settle in real time on a gross basis and are irrevocable once executed, while ACH "
         "payments are batch-processed and may be recalled under scheme rules before settlement. ISO 20022 "
         "carries structured remittance data end to end, improving sanctions screening precision and "
         "straight-through reconciliation. Rail choice trades speed and finality against cost and recall "
         "flexibility."),
        ("Card disputes and chargebacks",
         "A chargeback must be filed within 120 days of the transaction date under the scheme rules modeled "
         "here. For reported unauthorized card transactions, provisional credit is issued within 10 business "
         "days while the investigation runs. Merchants may represent with compelling evidence such as delivery "
         "confirmation or prior undisputed history; pre-arbitration follows if the issuer is not satisfied."),
        ("Fraud controls and authentication",
         "3-D Secure adds a cardholder authentication step for higher-risk card-not-present transactions, "
         "shifting liability to the issuer when authentication succeeds. Velocity rules, device fingerprinting "
         "and mule-network analytics complement step-up. An authorized push payment scam is initiated by the "
         "customer themselves under deception, unlike unauthorized fraud, so liability treatment and customer "
         "communication differ materially."),
        ("Settlement and reconciliation",
         "Net settlement reduces liquidity needs but concentrates risk until the cycle completes; gross "
         "settlement removes that exposure at the cost of intraday liquidity. Reconciliation runs at T+1 with "
         "breaks triaged by value and age. Unmatched items above threshold escalate same day, and aged breaks "
         "feed the operational risk loss database.")]),
    dict(code="SB-CON-240", title="Consumer Protection and Conduct", version="v1.5",
         owner="Conduct & Culture", approver="Chief Compliance Officer", sections=[
        ("Fair lending",
         "ECOA prohibits discrimination on prohibited bases in any aspect of a credit transaction. An adverse "
         "action notice within 30 days must state the specific principal reasons for denial or offer the right "
         "to request them. Pricing and underwriting models are tested for disparate impact, and overrides are "
         "logged with justification so that exceptions cannot quietly become policy."),
        ("Disclosures: APR and APY",
         "APR expresses the annual cost of credit including interest and mandatory fees, while APY expresses "
         "the annual yield on deposits after compounding. Quote screens must present both prominently and "
         "consistently; burying a fee outside the APR calculation is a disclosure violation even when the fee "
         "itself is permitted."),
        ("UDAAP and complaints",
         "Unfair, deceptive or abusive acts or practices are prohibited regardless of disclosure quality. "
         "Complaints are acknowledged within 5 business days and resolved within 30 calendar days, with "
         "root-cause analysis feeding product change. Repeat themes trigger a conduct review rather than "
         "individual goodwill payments alone."),
        ("Suitability and vulnerable customers",
         "Advisors recommend products only after a documented suitability and product fit assessment covering "
         "horizon, liquidity needs and risk tolerance. Vulnerable customers receive additional support: plain "
         "language summaries, cooling-off reminders and accessible channels. A sale that fails suitability is a "
         "conduct breach even if the customer signed.")]),
    dict(code="SB-OPS-250", title="Operational Risk and Resilience", version="v1.9",
         owner="Operational Risk Office", approver="Head of Operational Risk", sections=[
        ("RCSA and key risk indicators",
         "Risk and control self-assessments are refreshed quarterly by each business line, scoring inherent "
         "risk, control design and residual risk. Key risk indicators such as failed trades, staff turnover and "
         "system availability carry amber and red thresholds tied to escalation. Internal loss events are "
         "captured in a single database so capital models and control investment share one evidence base."),
        ("Business continuity objectives",
         "The recovery time objective for critical payment services is 4 hours, and the recovery point "
         "objective is 15 minutes, meaning at most fifteen minutes of data may be lost in a failover. Annual "
         "live-fire failover tests prove both numbers; a plan that has never been executed is treated as "
         "unproven and scored accordingly in the RCSA."),
        ("Third-party risk",
         "Vendors are tiered by criticality; critical providers require due diligence, concentration analysis "
         "and documented exit plans before contract signature. The outsourcing register records sub-contractors "
         "and data locations. A provider without a tested exit path is a single point of failure regardless of "
         "its current service levels."),
        ("Incident management",
         "Sev1 incidents must be acknowledged within 15 minutes and command a cross-functional bridge. Material "
         "incidents are notified to the regulator within 72 hours under the synthetic policy modeled here. A "
         "post-incident review within 10 business days assigns corrective actions with owners and dates; "
         "repeat causes escalate to the risk committee.")]),
    dict(code="SB-DEP-110", title="Retail Deposits and Protection", version="v2.1",
         owner="Retail Products Academy", approver="Head of Retail Products", sections=[
        ("Deposit products",
         "Demand deposits offer immediate access with variable rates; term deposits lock funds for a fixed "
         "tenor at a fixed rate. Early withdrawal from a term deposit incurs a penalty equal to 90 days of "
         "interest on the amount withdrawn, disclosed at opening and restated at renewal. Laddering tenors is "
         "the standard guidance for customers balancing yield and access."),
        ("Deposit guarantee coverage",
         "The synthetic Deposit Guarantee Scheme covers eligible deposits up to 250,000 per depositor per bank. "
         "Joint accounts are covered separately for each co-owner, so a two-owner joint account carries up to "
         "500,000 of coverage assuming equal shares. Investment products, bearer instruments and deposits "
         "placed through non-member entities are excluded, and staff must never describe them as guaranteed."),
        ("Interest accrual and APY",
         "Interest accrues on the daily balance method and is credited monthly. With monthly compounding, APY "
         "equals (1 + nominal/12)^12 − 1, where nominal is the stated annual rate as a decimal. A 4.00% nominal "
         "rate therefore yields an APY of about 4.07%. Quoting nominal and APY interchangeably is a disclosure "
         "error."),
        ("Account lifecycle",
         "Accounts with no customer-initiated activity for 24 months are flagged dormant, restricted for "
         "outbound payments and re-verified before reactivation. Unclaimed balances follow the escheatment "
         "calendar after the statutory period. KYC files are refreshed on a risk-based cycle, sooner for "
         "higher-risk customers.")]),
]

DRAFT_DOC = dict(
    code="SB-PAY-204", title="Card Dispute Handling — Operational Draft", version="v1.0-draft",
    owner="Payments Training",
    body=("### Dispute intake\nAgents log disputes with transaction date, channel and cardholder statement "
          "within one business day of contact. The intake script distinguishes unauthorized use from "
          "merchandise disputes because timelines and provisional credit duties differ.\n\n"
          "### Evidence and representment\nCompelling evidence includes delivery confirmation, device "
          "consistency and prior undisputed history with the merchant. Case files are retained for 24 months "
          "and quality-sampled weekly by team leads."))

SAMPLE_UPLOAD = dict(
    code="SB-GEN-302", title="Digital Onboarding Controls", version="v1.0-draft",
    owner="Digital Channels",
    body=("### Identity proofing\nRemote onboarding combines document capture with liveness detection. "
          "Failed liveness retries are capped at three before the session is routed to assisted review. "
          "Device reputation and geolocation consistency are recorded for every attempt.\n\n"
          "### First-payment verification\nThe first outbound payment from a new digital account is held "
          "for enhanced screening when the beneficiary is new and the amount exceeds the risk threshold. "
          "Customers receive plain-language status messages so holds do not read as unexplained failures."))

# ----------------------------------------------------------------------------
# Question seed templates — every seed is anchored to a literal source fact
# ----------------------------------------------------------------------------
def _c(key, fact, stem, correct, distractors, why, diff, bloom="Understand", kind="concept"):
    return dict(key=key, fact_key=fact, stem=stem, correct=correct, distractors=distractors,
                why=why, diff=diff, bloom=bloom, kind=kind)

SEEDS: dict[str, list[dict[str, Any]]] = {
 "aml": [
  _c("aml-edd", "Enhanced due diligence is mandatory",
     "Which customer segment requires enhanced due diligence (EDD) under the approved AML standard?",
     "Politically exposed persons and customers from high-risk jurisdictions",
     ["All customers under the age of 25", "Any customer opening a term deposit",
      "Customers who use mobile banking more than weekly"],
     "EDD targets higher-risk relationships; the standard explicitly names PEPs and high-risk jurisdictions.", 2.2),
  _c("aml-bo", "25% or more",
     "At what ownership threshold must a natural person be verified as a beneficial owner?",
     "25% or more of shares or voting rights",
     ["10% or more of shares only", "50% plus one share", "Any ownership stake, however small"],
     "The threshold is a bright line in the CDD standard.", 2.4, "Remember"),
  _c("aml-sar", "within 30 calendar days",
     "What is the maximum filing deadline for a suspicious activity report after internal detection?",
     "Within 30 calendar days, and sooner if funds are still moving",
     ["Within 90 calendar days", "Only at the next quarterly compliance review",
      "Within 24 hours in every case"],
     "The policy sets an outer deadline but requires faster action when funds are in motion.", 2.8, "Remember"),
  _c("aml-tip", "Tipping off",
     "A relationship manager suspects a customer of laundering and mentions the pending report to them. This is:",
     "A prohibited tipping-off offence and a disciplinary matter",
     ["Good client service that builds trust", "Required so the customer can respond",
      "Permitted once the report is filed"],
     "Disclosure of a report or investigation to the customer is strictly prohibited.", 2.6, "Analyze", "scenario"),
  _c("aml-stage", "Placement is the initial entry",
     "Splitting illicit cash into small deposits across branches is an example of which laundering stage?",
     "Placement", ["Layering", "Integration", "Structuring is not part of laundering"],
     "Placement is the first entry of illicit funds into the system; structuring is a placement technique.", 2.0, "Understand"),
  _c("aml-san", "within 24 hours",
     "A sanctions match is confirmed as a true positive. What does the standard require?",
     "Freeze immediately and report to the authority within 24 hours",
     ["Release the payment and monitor the customer", "Wait for the daily batch re-screen",
      "Report at month end with other exceptions"],
     "True matches combine immediate freezing with a 24-hour reporting duty.", 3.0, "Apply", "scenario"),
 ],
 "cap": [
  _c("cap-min", "minimum CET1 ratio of 4.5%",
     "What is the Basel III minimum CET1 ratio before buffers?",
     "4.5% of risk-weighted assets", ["6.0% of risk-weighted assets", "8.0% of risk-weighted assets",
      "3.0% of total exposure"], "4.5% is the CET1 floor; 6% and 8% are the Tier 1 and total capital minima.", 2.0, "Remember"),
  _c("cap-buffer", "effective CET1 requirement of 7.0%",
     "Including the 2.5% capital conservation buffer, the effective CET1 requirement is:",
     "7.0% of risk-weighted assets", ["4.5% of risk-weighted assets", "9.5% of risk-weighted assets",
      "10.5% of risk-weighted assets"], "4.5% minimum plus 2.5% buffer gives 7.0%; 10.5% is the effective total capital figure.", 2.4),
  dict(key="cap-ratio", kind="numeric", bloom="Apply", diff=3.1,
       fact_key="CET1 ratio is computed as",
       stem="A bank reports CET1 capital of ${c}m against risk-weighted assets of ${r}m. What is its CET1 ratio?",
       params={"c": (38, 72, 1), "r": (760, 1240, 20)},
       compute=lambda p: round(100 * p["c"] / p["r"], 1),
       fmt="{v:.1f}%",
       distract=lambda v, p: [round(v + 1.3, 1), round(max(v - 0.9, 0.1), 1), round(100 * p["c"] / (p["r"] * 0.82), 1)],
       why="Apply the definition from the source: CET1 capital divided by RWA, as a percentage."),
  _c("cap-lev", "minimum of 3%",
     "The leverage ratio backstop is defined as:",
     "Tier 1 capital divided by total exposure, minimum 3%",
     ["CET1 capital divided by RWA, minimum 3%", "Total capital divided by deposits, minimum 5%",
      "HQLA divided by exposures, minimum 3%"],
     "Leverage is non-risk-based: Tier 1 over total exposure, ignoring risk weights.", 2.6),
  _c("cap-payout", "restrictions on dividends",
     "A bank's CET1 falls into the conservation buffer range. What follows automatically?",
     "Scaled restrictions on dividends, buybacks and discretionary bonuses",
     ["Immediate withdrawal of the banking licence", "A forced rights issue within 30 days",
      "Nothing — buffers are advisory"],
     "Buffer usage triggers payout limits scaled to the shortfall; the buffer is meant to be usable.", 2.8, "Apply", "scenario"),
 ],
 "crd": [
  _c("crd-dti", "43% is outside policy",
     "Under the approved underwriting standard, a debt-to-income ratio above which level is outside policy?",
     "43%", ["36%", "28%", "50%"], "36% is the origination target; above 43% is outside policy entirely.", 2.2, "Remember"),
  _c("crd-ltv", "requires mortgage insurance",
     "A mortgage is requested at 88% loan-to-value. What does policy require?",
     "Mortgage insurance or additional collateral above 80% LTV",
     ["Automatic denial in every case", "A higher DTI allowance to compensate",
      "Nothing — LTV is informational only"],
     "LTV above 80% must be mitigated with insurance or extra collateral.", 2.4, "Apply", "scenario"),
  dict(key="crd-el", kind="numeric", bloom="Apply", diff=3.3,
       fact_key="EL = PD × LGD × EAD",
       stem="An exposure has PD of {p}%, LGD of {l}% and EAD of ${e}k. What is the expected loss?",
       params={"p": (1, 6, 1), "l": (30, 60, 5), "e": (50, 400, 25)},
       compute=lambda p: round(p["e"] * 1000 * p["p"] * p["l"] / 10000, 0),
       fmt="${v:,.0f}",
       distract=lambda v, p: [round(p["e"] * 1000 * p["p"] / 100, 0), round(p["e"] * 1000 * p["l"] / 100, 0),
                              round(v * 100, 0)],
       why="Multiply all three factors with percentages converted to decimals: EL = PD × LGD × EAD."),
  _c("crd-s2", "30 days past due",
     "Under IFRS 9, an exposure 35 days past due is presumptively in which stage?",
     "Stage 2 — significant increase in credit risk, lifetime ECL",
     ["Stage 1 — 12-month ECL", "Stage 3 — credit-impaired", "Outside IFRS 9 scope"],
     "More than 30 days past due creates a rebuttable presumption of SICR (Stage 2).", 3.0),
  _c("crd-s1", "12-month expected credit losses",
     "Stage 1 performing exposures carry which loss allowance?",
     "12-month expected credit losses",
     ["Lifetime expected credit losses", "No allowance until default",
      "Only incurred losses already evidenced"],
     "Stage 1 uses 12-month ECL; lifetime ECL begins at Stage 2.", 2.2, "Remember"),
 ],
 "liq": [
  dict(key="liq-lcr", kind="numeric", bloom="Apply", diff=3.2,
       fact_key="30-day stress horizon",
       stem="A bank holds HQLA of ${h}m and projected 30-day stress net outflows of ${o}m. What is its LCR?",
       params={"h": (90, 260, 5), "o": (120, 240, 5)},
       compute=lambda p: round(100 * p["h"] / p["o"], 1),
       fmt="{v:.1f}%",
       distract=lambda v, p: [round(100 * p["o"] / p["h"], 1), round(100 * p["h"] / (p["o"] * 0.85), 1),
                              round(v + 12.0, 1)],
       why="LCR = HQLA ÷ net stress outflows over 30 days; the minimum is 100%."),
  _c("liq-nsfr", "one-year horizon",
     "The NSFR differs from the LCR primarily because it:",
     "Assesses stable funding against illiquid assets over a one-year horizon",
     ["Measures intraday liquidity only", "Applies only to trading books",
      "Uses a 30-day horizon with haircuts"],
     "NSFR is the structural, one-year counterpart to the 30-day LCR.", 2.6),
  _c("liq-hqla", "capped at 40%",
     "What share of the HQLA stock may Level 2 assets represent?",
     "At most 40%, with haircuts applied",
     ["Up to 100% if sovereign-backed", "At most 15% in all cases", "No cap — quality is priced, not limited"],
     "Level 2 is capped at 40% of HQLA and haircut; Level 1 counts without haircut.", 2.8, "Remember"),
  _c("liq-ewi", "top-10 depositors",
     "Which concentration indicator breaches the amber guidance in the standard?",
     "Top-10 depositors providing more than 20% of total funding",
     ["Top-10 depositors below 5% of funding", "Retail deposits exceeding 60% of funding",
      "Any use of central bank facilities"],
     "Funding concentration above the 20% top-10 guidance is an early warning trigger.", 3.0, "Analyze", "scenario"),
  _c("liq-cfp", "contingency funding",
     "A red early-warning threshold is hit. The standard response is to:",
     "Activate the contingency funding plan and escalate through Treasury to ALCO",
     ["Wait for the next monthly ALCO pack", "Raise deposit rates immediately without escalation",
      "Suspend all outbound payments indefinitely"],
     "Red thresholds activate the CFP with a defined escalation chain and rehearsed playbooks.", 2.8, "Apply", "scenario"),
 ],
 "pay": [
  _c("pay-wire", "irrevocable once executed",
     "Which statement about payment rails is correct under the standard?",
     "Wires settle gross in real time and are irrevocable; ACH is batched and recallable before settlement",
     ["Wires can always be recalled within 24 hours", "ACH settles instantly and irrevocably",
      "Both rails are identical in finality"],
     "Finality and recall flexibility are the core trade-off between the rails.", 2.4),
  _c("pay-cb", "within 120 days",
     "What is the chargeback filing deadline in the modeled scheme rules?",
     "Within 120 days of the transaction date",
     ["Within 30 days of the statement date", "Within 10 business days of discovery",
      "There is no deadline for fraud cases"],
     "The scheme deadline runs from the transaction date, not discovery.", 2.2, "Remember"),
  _c("pay-prov", "10 business days",
     "A customer reports an unauthorized card transaction. Provisional credit is due:",
     "Within 10 business days while the investigation runs",
     ["Only after the merchant accepts liability", "Within 120 days", "At the end of the billing cycle"],
     "Provisional credit protects the customer during the investigation window.", 2.6, "Apply", "scenario"),
  _c("pay-3ds", "3-D Secure adds",
     "The primary role of 3-D Secure in card-not-present flows is to:",
     "Add cardholder authentication for higher-risk transactions and shift liability on success",
     ["Encrypt the settlement file between schemes", "Guarantee the merchant never receives disputes",
      "Replace the need for sanctions screening"],
     "3DS is step-up authentication with a liability consequence, not a settlement control.", 2.6),
  _c("pay-app", "authorized push payment scam",
     "A customer is deceived into sending a payment themselves. This is best classified as:",
     "An authorized push payment scam — liability and communication differ from unauthorized fraud",
     ["Unauthorized fraud with automatic full refund", "A chargeback-eligible merchandise dispute",
      "A settlement break for reconciliation"],
     "Customer-initiated deception is treated differently from unauthorized execution.", 3.2, "Analyze", "scenario"),
 ],
 "con": [
  _c("con-ecoa", "prohibits discrimination",
     "ECOA prohibits discrimination:",
     "On prohibited bases in any aspect of a credit transaction",
     ["Only in advertised rates", "Only after a loan is booked", "Only for existing customers"],
     "The prohibition covers the whole credit lifecycle, including marketing and pricing.", 2.0, "Remember"),
  _c("con-aa", "adverse action notice within 30 days",
     "After denying a credit application, the adverse action notice must be sent:",
     "Within 30 days, stating specific reasons or the right to request them",
     ["Within 5 business days with a goodwill payment", "Only if the applicant asks twice",
      "At the next quarterly statement"],
     "The 30-day notice with specific reasons is a core fair-lending duty.", 2.4, "Apply", "scenario"),
  _c("con-apr", "APR expresses",
     "Which pairing of disclosure measures is correct?",
     "APR = annual cost of credit including fees; APY = annual deposit yield after compounding",
     ["APR = deposit yield; APY = loan cost", "Both measure loan cost with different fees",
      "APY excludes compounding by definition"],
     "APR faces the borrower; APY faces the depositor and includes compounding.", 2.2),
  _c("con-comp", "5 business days",
     "The complaint standard requires acknowledgment and resolution within:",
     "5 business days and 30 calendar days respectively, with root-cause analysis",
     ["24 hours and 7 days respectively", "30 business days and 90 calendar days respectively",
      "No fixed timelines — goodwill only"],
     "Fixed service timelines plus root-cause learning define the standard.", 2.6, "Remember"),
  _c("con-suit", "suitability and product fit",
     "A signed application for a product that fails the documented fit assessment is:",
     "A conduct breach despite the signature",
     ["Valid because the customer consented", "Acceptable if fees were disclosed",
      "Only a problem if the customer complains"],
     "Suitability is assessed before recommendation; signature does not cure a mis-sale.", 3.0, "Analyze", "scenario"),
 ],
 "ops": [
  _c("ops-rcsa", "refreshed quarterly",
     "How often are risk and control self-assessments refreshed?",
     "Quarterly, scoring inherent risk, control design and residual risk",
     ["Annually alongside the audit", "Only after a loss event", "Every three years"],
     "The RCSA cadence is quarterly with threshold-linked KRIs.", 2.0, "Remember"),
  _c("ops-rto", "recovery time objective",
     "The recovery time objective (RTO) for critical payment services expresses:",
     "The maximum tolerable time to restore service — 4 hours in this standard",
     ["The maximum data loss measured in time — 15 minutes", "The vendor response SLA",
      "The regulator notification window"],
     "RTO is restoration time; RPO is the separate data-loss objective.", 2.6),
  _c("ops-rpo", "recovery point objective is 15 minutes",
     "Under the continuity standard, the maximum data that may be lost in a failover is:",
     "15 minutes, set by the recovery point objective",
     ["4 hours, set by the RTO", "24 hours of end-of-day batches", "Zero — synchronous in all cases"],
     "RPO caps data loss at 15 minutes; 4 hours is the RTO for service restoration.", 2.8, "Remember"),
  _c("ops-tpp", "exit plans",
     "Before signing a critical outsourcing contract, the standard requires:",
     "Due diligence, concentration analysis and a documented, tested exit plan",
     ["Only a price benchmark", "A marketing reference from the vendor",
      "Approval solely from the business line"],
     "Critical providers need proven exit paths, not just good current service levels.", 2.8, "Apply", "scenario"),
  _c("ops-sev", "acknowledged within 15 minutes",
     "A Sev1 incident is declared. The acknowledgment requirement is:",
     "Within 15 minutes, with a cross-functional bridge stood up",
     ["Within 4 hours per the RTO", "By the next business morning",
      "Within 72 hours with the regulator notice"],
     "Sev1 acknowledgment is 15 minutes; 72 hours is the separate regulatory notification window.", 2.6, "Remember"),
 ],
 "dep": [
  _c("dep-cov", "250,000 per depositor per bank",
     "The synthetic Deposit Guarantee Scheme covers eligible deposits up to:",
     "250,000 per depositor per bank",
     ["250,000 per account regardless of owners", "500,000 per depositor across all banks",
      "Unlimited for retail term deposits"],
     "Coverage is per depositor per bank — not per account, not across banks.", 2.0, "Remember"),
  dict(key="dep-joint", kind="numeric", bloom="Apply", diff=3.0,
       fact_key="each co-owner",
       stem="A joint account holds ${b} with {n} co-owners in equal shares. Under the DGS, total coverage is:",
       params={"b": (300000, 900000, 50000), "n": (2, 3, 1)},
       compute=lambda p: min(p["b"], 250000 * p["n"]),
       fmt="${v:,.0f}",
       distract=lambda v, p: [250000, p["b"], 250000 * (p["n"] - 1)],
       why="Each co-owner is covered separately up to 250,000; total coverage is the balance capped at 250,000 × owners."),
  _c("dep-ewp", "90 days of interest",
     "The early-withdrawal penalty on a term deposit equals:",
     "90 days of interest on the amount withdrawn",
     ["10% of the principal in all cases", "All interest earned to date",
      "One monthly account fee"],
     "The penalty is interest-based and disclosed at opening and renewal.", 2.2, "Remember"),
  dict(key="dep-apy", kind="numeric", bloom="Apply", diff=3.4,
       fact_key="monthly compounding",
       stem="A term deposit quotes a {r}.00% nominal annual rate with monthly compounding. The APY is closest to:",
       params={"r": (3, 6, 1)},
       compute=lambda p: round(((1 + p["r"] / 1200) ** 12 - 1) * 100, 2),
       fmt="{v:.2f}%",
       distract=lambda v, p: [float(p["r"]), round(((1 + p["r"] / 36500) ** 365 - 1) * 100, 2),
                              round(((1 + p["r"] / 200) ** 2 - 1) * 100, 2)],
       why="Compound the monthly rate twelve times: APY = (1 + nominal/12)^12 − 1."),
  _c("dep-dorm", "24 months",
     "An account becomes dormant after how long without customer-initiated activity?",
     "24 months, then restricted and re-verified before reactivation",
     ["6 months, then closed automatically", "12 months, with no restrictions",
      "36 months, then escheated immediately"],
     "Dormancy at 24 months triggers restriction and re-verification; escheatment is a later, separate step.", 2.2, "Remember"),
 ],
}

# ----------------------------------------------------------------------------
# CSS — full dark "trading desk" theme, ledger-grid background, custom scrollbars
# ----------------------------------------------------------------------------
CSS = """
<style>
:root{color-scheme:dark;}
html,body,[data-testid="stAppViewContainer"]{background:#0A101F;color:#D9E2F2;}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 560px at 88% -8%, rgba(76,201,240,.09), transparent 60%),
 radial-gradient(900px 520px at -8% 108%, rgba(232,180,76,.08), transparent 60%),
 repeating-linear-gradient(0deg, rgba(147,164,191,.035) 0 1px, transparent 1px 44px),
 repeating-linear-gradient(90deg, rgba(147,164,191,.028) 0 1px, transparent 1px 44px),
 linear-gradient(180deg,#0A101F,#0B1220);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"]{display:none;}
[data-testid="stDecoration"]{height:3px;background:linear-gradient(90deg,#E8B44C,#35C4C8,#9D8CFF);}
#MainMenu,footer{visibility:hidden;}
.block-container,[data-testid="stMainBlockContainer"]{padding-top:1.6rem;padding-bottom:3rem;max-width:1320px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1424,#0A101F);border-right:1px solid #1E2C47;}
[data-testid="stSidebarCollapsedControl"] button{color:#E8B44C;background:#101A2E;border:1px solid #26385A;}
h1,h2{font-family:Georgia,'Times New Roman',serif;color:#F3F6FC;letter-spacing:.2px;}
h3{color:#F3F6FC;} h4{color:#E8B44C;}
p,li{color:#D9E2F2;}
[data-testid="stCaptionContainer"] p, small{color:#93A4BF;}
[data-testid="stWidgetLabel"] p,label{color:#C6D2E6;}
a{color:#E8B44C;}
hr{border-color:#223354;}
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button,
[data-testid="stBaseButton-secondary"],[data-testid="stFileUploaderDropzone"] button{
 background:#152238;color:#EAF0FA;border:1px solid #2E4266;border-radius:10px;transition:all .15s ease;}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover,
[data-testid="stBaseButton-secondary"]:hover{border-color:#E8B44C;color:#E8B44C;box-shadow:0 0 0 3px rgba(232,180,76,.14);}
button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"]{
 background:linear-gradient(135deg,#E8B44C,#C98F2B)!important;color:#14100A!important;border:none!important;font-weight:700;}
button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.1);box-shadow:0 4px 18px rgba(232,180,76,.35);}
button:focus-visible{outline:2px solid #35C4C8;outline-offset:2px;}
button:disabled{opacity:.45;}
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid #223354;}
.stTabs [data-baseweb="tab"]{color:#93A4BF;background:transparent;}
.stTabs [aria-selected="true"]{color:#E8B44C;}
[data-baseweb="tab-highlight"]{background:#E8B44C;}
[data-baseweb="tab-border"]{background:#223354;}
[data-testid="stExpander"] details{background:#101A2E;border:1px solid #26385A;border-radius:12px;}
[data-testid="stExpander"] summary{color:#D9E2F2;}
[data-testid="stExpander"] summary:hover{color:#E8B44C;}
[data-testid="stExpander"] summary svg{fill:#93A4BF;}
[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,#121E36,#0F1830);
 border:1px solid #26385A;border-radius:14px;}
[data-testid="stAlert"]{background:#12203A;border:1px solid #2E4266;color:#D9E2F2;border-radius:12px;}
input,textarea,[data-baseweb="input"],[data-baseweb="base-input"]{
 background:#0F1830!important;color:#EAF0FA!important;border-color:#2A3B5E!important;}
input::placeholder,textarea::placeholder{color:#7C8DA9;}
[data-baseweb="select"]>div{background:#0F1830;border-color:#2A3B5E;color:#EAF0FA;}
[data-baseweb="select"] svg{fill:#93A4BF;}
div[data-baseweb="popover"]>div,ul[role="listbox"]{background:#101A2E!important;border:1px solid #2A3B5E;}
ul[role="listbox"] li{color:#D9E2F2;}
ul[role="listbox"] li:hover{background:#1A2A47;}
ul[role="listbox"] li[aria-selected="true"]{background:#22355C;color:#E8B44C;}
span[data-baseweb="tag"]{background:#22355C;color:#D9E2F2;}
[data-baseweb="slider"] div[role="slider"]{background:#E8B44C;border-color:#E8B44C;box-shadow:0 0 0 4px rgba(232,180,76,.16);}
[data-baseweb="slider"]>div{background:#223354;}
[data-baseweb="slider"]>div>div{background:linear-gradient(90deg,#B07E24,#E8B44C);}
[data-testid="stSliderTickBar"]{color:#93A4BF;}
label[data-baseweb="radio"]>div:first-child{border-color:#3A4E77;}
label[data-baseweb="radio"] div[aria-checked="true"]{background:#E8B44C!important;border-color:#E8B44C!important;}
label[data-baseweb="checkbox"] div[aria-checked="true"]{background:#E8B44C!important;border-color:#E8B44C!important;}
[data-testid="stToggle"] div[aria-checked="true"]{background:#E8B44C!important;}
[data-baseweb="radio"] p,[data-baseweb="checkbox"] p{color:#D9E2F2;}
[data-testid="stProgress"]>div>div{background:#223354;}
[data-testid="stProgress"]>div>div>div{background:linear-gradient(90deg,#B07E24,#E8B44C);}
[data-testid="stFileUploaderDropzone"]{background:#0F1830;border:1px dashed #3A4E77;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] small{color:#93A4BF;}
[data-testid="stToast"]{background:#152238;border:1px solid #E8B44C;color:#EAF0FA;}
div[data-baseweb="tooltip"]{background:#152238;color:#D9E2F2;}
[data-testid="stNumberInput"] button{background:#152238;color:#E8B44C;border-color:#2A3B5E;}
[data-testid="stSidebar"] div[role="radiogroup"]>label{padding:8px 12px;border-radius:10px;margin:2px 0;
 border:1px solid transparent;transition:all .15s;width:100%;}
[data-testid="stSidebar"] div[role="radiogroup"]>label:hover{background:#152238;border-color:#2E4266;}
[data-testid="stSidebar"] div[role="radiogroup"]>label>div:first-child{display:none;}
[data-testid="stSidebar"] div[role="radiogroup"]>label:has(input:checked){
 background:linear-gradient(135deg,rgba(232,180,76,.18),rgba(53,196,200,.10));border-color:#B07E24;}
[data-testid="stSidebar"] div[role="radiogroup"]>label:has(input:checked) p{color:#E8B44C;font-weight:700;}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#0A101F;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#B07E24,#6E5017);border-radius:8px;border:2px solid #0A101F;}
*::-webkit-scrollbar-thumb:hover{background:#E8B44C;}
*{scrollbar-color:#B07E24 #0A101F;scrollbar-width:thin;}
.bk-eyebrow{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:#93A4BF;font-weight:700;margin-bottom:4px;}
.bk-brand{font-family:Georgia,serif;font-size:26px;color:#F3F6FC;line-height:1.1;}
.bk-brand b{color:#E8B44C;font-weight:700;}
.bk-chip{display:inline-flex;align-items:center;gap:6px;font-size:11px;color:#B9C6DC;border:1px solid #223354;
 padding:3px 10px;border-radius:999px;background:#0D1628;margin:2px 3px 2px 0;}
.bk-dot{width:8px;height:8px;border-radius:50%;background:#34D399;display:inline-block;animation:pulse 1.6s infinite;}
.bk-dot.off{background:#5B6B87;animation:none;}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(52,211,153,.5);}50%{box-shadow:0 0 0 6px rgba(52,211,153,0);}}
.bk-ribbon{display:flex;gap:10px;align-items:flex-start;padding:9px 14px;border-radius:10px;font-size:12.5px;
 border:1px solid rgba(245,165,36,.5);background:rgba(245,165,36,.08);color:#F5D48F;margin:10px 0 4px;}
.bk-banner{display:flex;gap:10px;align-items:flex-start;padding:12px 14px;border-radius:12px;border:1px solid;
 font-size:13.5px;margin:8px 0;color:#D9E2F2;}
.bk-info{border-color:rgba(76,201,240,.5);background:rgba(76,201,240,.08);}
.bk-warn{border-color:rgba(245,165,36,.5);background:rgba(245,165,36,.08);}
.bk-ok{border-color:rgba(52,211,153,.5);background:rgba(52,211,153,.08);}
.bk-bad{border-color:rgba(240,86,106,.55);background:rgba(240,86,106,.09);}
.bk-cert{border-color:rgba(157,140,255,.55);background:rgba(157,140,255,.09);}
.bk-card{background:linear-gradient(180deg,#131F36,#0F1830);border:1px solid #26385A;border-radius:14px;
 padding:16px 18px;margin:8px 0;box-shadow:0 10px 26px rgba(0,0,0,.32);}
.bk-enter{animation:rise .45s ease both;}
@keyframes rise{from{opacity:0;transform:translateY(7px);}to{opacity:1;transform:none;}}
.bk-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin:8px 0;}
.bk-kpi{background:linear-gradient(180deg,#131F36,#0F1830);border:1px solid #26385A;border-radius:14px;padding:13px 15px;}
.bk-kpi .l{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:#93A4BF;font-weight:700;}
.bk-kpi .v{font-size:27px;font-weight:800;color:#E8B44C;font-variant-numeric:tabular-nums;line-height:1.25;}
.bk-kpi .v.w{color:#F3F6FC;} .bk-kpi .s{font-size:11.5px;color:#93A4BF;}
.b{display:inline-block;padding:2px 10px;border-radius:999px;font-size:10.5px;font-weight:700;letter-spacing:.06em;
 border:1px solid;margin:1px 3px 1px 0;text-transform:uppercase;}
.b-gold{color:#E8B44C;border-color:#B07E24;background:rgba(232,180,76,.10);}
.b-teal{color:#35C4C8;border-color:#1E7F82;background:rgba(53,196,200,.10);}
.b-green{color:#34D399;border-color:#1F8A63;background:rgba(52,211,153,.10);}
.b-red{color:#F0566A;border-color:#9E3341;background:rgba(240,86,106,.10);}
.b-violet{color:#9D8CFF;border-color:#5F51B3;background:rgba(157,140,255,.10);}
.b-amber{color:#F5A524;border-color:#9C6A15;background:rgba(245,165,36,.10);}
.b-slate{color:#93A4BF;border-color:#33456B;background:rgba(147,164,191,.08);}
.bk-bar{height:8px;background:#1B2A47;border-radius:99px;overflow:hidden;flex:1;}
.bk-bar>i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#35C4C8,#E8B44C);transition:width .4s;}
.bk-mrow{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:13px;}
.bk-mrow .n{width:110px;color:#C6D2E6;} .bk-mrow .p{width:44px;text-align:right;color:#E8B44C;font-weight:700;font-variant-numeric:tabular-nums;}
.bk-tablewrap{overflow:auto;border:1px solid #26385A;border-radius:12px;margin:8px 0;}
.bk-tablewrap table{width:100%;border-collapse:collapse;font-size:13px;}
.bk-tablewrap th{position:sticky;top:0;background:#152238;color:#E8B44C;text-transform:uppercase;letter-spacing:.08em;
 font-size:10.5px;padding:10px;text-align:left;border-bottom:1px solid #2E4266;z-index:1;}
.bk-tablewrap td{padding:9px 10px;border-bottom:1px solid #1B2A47;color:#D9E2F2;font-variant-numeric:tabular-nums;vertical-align:top;}
.bk-tablewrap tr:hover td{background:#152238;}
.bk-tablewrap tr.hl td{background:rgba(232,180,76,.07);}
.bk-tape{overflow:hidden;border:1px solid #26385A;background:#0D1628;border-radius:10px;margin:10px 0;}
.bk-tape-inner{display:inline-flex;gap:42px;padding:9px 0;white-space:nowrap;animation:tape 42s linear infinite;will-change:transform;}
.bk-tape:hover .bk-tape-inner{animation-play-state:paused;}
.bk-tape.paused .bk-tape-inner{animation-play-state:paused;}
@keyframes tape{from{transform:translateX(0);}to{transform:translateX(-50%);}}
.bk-tape span{font-size:12.5px;color:#B9C6DC;} .bk-tape b{color:#E8B44C;font-weight:700;}
.bk-feed{max-height:330px;overflow:auto;padding-right:4px;}
.bk-feed-item{display:flex;gap:10px;padding:8px 6px;border-bottom:1px solid #1B2A47;font-size:13px;align-items:baseline;}
.bk-feed-item:first-child{animation:rise .5s ease both;}
.bk-feed-item .t{color:#7C8DA9;font-size:11px;font-variant-numeric:tabular-nums;min-width:62px;}
.bk-stem{font-family:Georgia,serif;font-size:20px;line-height:1.5;color:#F3F6FC;margin:8px 0 4px;}
.bk-quote{border-left:3px solid #E8B44C;padding:8px 12px;background:rgba(232,180,76,.06);border-radius:0 10px 10px 0;
 font-style:italic;color:#E7D9B8;font-size:13.5px;margin:8px 0;}
mark{background:rgba(232,180,76,.24);color:#F5D48F;padding:0 2px;border-radius:3px;}
.bk-ev{border:1px solid #26385A;border-radius:12px;padding:12px 14px;margin:8px 0;background:#0F1830;}
.bk-ev .h{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px;font-size:12px;color:#93A4BF;}
.bk-ev .x{font-size:13px;line-height:1.55;color:#C9D5E8;}
.bk-score{display:inline-block;min-width:120px;}
.bk-verdict{border-radius:12px;padding:12px 16px;font-size:15px;font-weight:700;margin:10px 0;border:1px solid;}
.bk-verdict.ok{border-color:#1F8A63;background:linear-gradient(135deg,rgba(52,211,153,.14),rgba(53,196,200,.06));color:#7CE7BE;}
.bk-verdict.no{border-color:#9E3341;background:linear-gradient(135deg,rgba(240,86,106,.14),rgba(245,165,36,.05));color:#F79AA6;}
.bk-certcard{border:2px solid #B07E24;outline:1px solid #B07E24;outline-offset:5px;border-radius:6px;
 background:radial-gradient(600px 300px at 50% -20%,rgba(232,180,76,.12),transparent),linear-gradient(180deg,#131F36,#0E1626);
 padding:30px 34px;text-align:center;margin:14px 0;}
.bk-certcard .t{font-family:Georgia,serif;font-size:24px;color:#E8B44C;letter-spacing:.06em;}
.bk-certcard .n{font-family:Georgia,serif;font-size:32px;color:#F3F6FC;margin:10px 0;}
.bk-certcard .m{color:#B9C6DC;font-size:13.5px;line-height:1.7;}
.bk-certcard .v{font-family:ui-monospace,Consolas,monospace;color:#35C4C8;font-size:15px;letter-spacing:.14em;margin-top:10px;}
.bk-certcard .d{margin-top:14px;font-size:11.5px;color:#F5D48F;border:1px solid rgba(245,165,36,.5);
 background:rgba(245,165,36,.07);border-radius:8px;padding:8px 12px;}
.bk-dots{color:#E8B44C;letter-spacing:2px;font-size:12px;} .bk-dots i{color:#33456B;font-style:normal;}
.bk-empty{border:1px dashed #33456B;border-radius:12px;padding:22px;text-align:center;color:#93A4BF;margin:10px 0;}
@media (max-width:900px){.bk-brand{font-size:20px;} .bk-stem{font-size:17px;} .bk-kpi .v{font-size:22px;}
 .bk-mrow .n{width:84px;} .block-container{padding-left:1rem;padding-right:1rem;}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>
"""

# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def esc(x: Any) -> str: return html.escape(str(x))
def clamp(v: float, lo: float, hi: float) -> float: return max(lo, min(hi, v))
def sigmoid(x: float) -> float: return 1.0 / (1.0 + math.exp(-x))
def uid(prefix: str) -> str: return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"
def jdump(x: Any) -> str: return json.dumps(x, ensure_ascii=False)
def jload(s: str | None, default: Any) -> Any:
    try: return json.loads(s) if s else default
    except Exception: return default
def now_iso() -> str: return datetime.now().isoformat(timespec="seconds")
def parse_iso(s: str) -> datetime: return datetime.fromisoformat(s)
def fmt_int(v: float) -> str: return f"{int(v):,}"
def fmt_pct(v: float, dp: int = 1) -> str: return f"{v:.{dp}f}%"
def clock(iso: str) -> str: return parse_iso(iso).strftime("%H:%M:%S")
def date_s(iso: str) -> str: return parse_iso(iso).strftime("%d %b %Y")

# ----------------------------------------------------------------------------
# Database layer (SQLite; per-operation connections, safe on Windows)
# ----------------------------------------------------------------------------
def db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def qrows(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    with closing(db_conn()) as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]

def qone(sql: str, args: tuple = ()) -> dict[str, Any] | None:
    r = qrows(sql, args)
    return r[0] if r else None

def execute(sql: str, args: tuple = ()) -> None:
    with closing(db_conn()) as c:
        c.execute(sql, args); c.commit()

def dfq(sql: str, args: tuple = ()) -> pd.DataFrame:
    with closing(db_conn()) as c:
        return pd.read_sql_query(sql, c, params=args)

def get_meta(key: str, default: Any = None) -> Any:
    r = qone("SELECT value FROM meta WHERE key=?", (key,))
    return jload(r["value"], default) if r else default

def set_meta(key: str, value: Any) -> None:
    execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, jdump(value)))

EVENT_ICON = {"attempt_correct": "✅", "attempt_wrong": "❌", "ingest": "📥", "approve": "🛡️",
              "reject": "🚫", "generate": "🛠️", "exam": "📝", "credential": "🎓", "revoke": "⚠️",
              "read": "📚", "system": "⚙️", "retire": "🗄️"}

def log_event(kind: str, actor: str, message: str, ts: str | None = None) -> None:
    execute("INSERT INTO events(ts,kind,actor,message) VALUES(?,?,?,?)",
            (ts or now_iso(), kind, actor, message))

def prune_events() -> None:
    execute("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 600)")

def init_db() -> None:
    with closing(db_conn()) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, code TEXT, title TEXT, version TEXT,
          status TEXT, owner TEXT, approved_by TEXT, approved_on TEXT, created_on TEXT, body TEXT, sections_count INT);
        CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc_id TEXT, section TEXT, ordinal INT, text TEXT, topics TEXT);
        CREATE TABLE IF NOT EXISTS topics(id TEXT PRIMARY KEY, name TEXT, category TEXT, description TEXT, status TEXT, keywords TEXT);
        CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY, topic_id TEXT, stem TEXT, options TEXT, correct INT,
          difficulty REAL, bloom TEXT, kind TEXT, evidence TEXT, explanation TEXT, status TEXT, created_by TEXT,
          created_on TEXT, reviewed_by TEXT, review_note TEXT, priority INT DEFAULT 0, times_served INT DEFAULT 0, times_correct INT DEFAULT 0);
        CREATE TABLE IF NOT EXISTS learners(id TEXT PRIMARY KEY, name TEXT, persona TEXT, theta TEXT, is_user INT, joined TEXT);
        CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, learner_id TEXT, question_id TEXT,
          topic_id TEXT, chosen INT, correct INT, confidence REAL, seconds REAL, mode TEXT, ts TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, actor TEXT, message TEXT);
        CREATE TABLE IF NOT EXISTS exams(id TEXT PRIMARY KEY, learner_id TEXT, started TEXT, submitted TEXT,
          question_ids TEXT, answers TEXT, flags TEXT, score REAL, passed INT, status TEXT, auto INT DEFAULT 0, simulated INT DEFAULT 0);
        CREATE TABLE IF NOT EXISTS credentials(id TEXT PRIMARY KEY, learner_id TEXT, exam_id TEXT, score REAL, passed INT,
          issued TEXT, status TEXT, verify TEXT, note TEXT, simulated INT DEFAULT 0);
        CREATE INDEX IF NOT EXISTS ix_att_l ON attempts(learner_id);
        CREATE INDEX IF NOT EXISTS ix_att_ts ON attempts(ts);
        CREATE INDEX IF NOT EXISTS ix_q_status ON questions(status);
        """)
        c.commit()

# ----------------------------------------------------------------------------
# Ingestion, topic extraction, retrieval (TF-IDF sparse embeddings)
# ----------------------------------------------------------------------------
def split_sections(body: str) -> list[tuple[str, str]]:
    parts = re.split(r"^###\s+(.+)$", body, flags=re.M)
    out: list[tuple[str, str]] = []
    for i in range(1, len(parts), 2):
        t, b = parts[i].strip(), parts[i + 1].strip()
        if b:
            if len(b) > 1100:
                mid = b.find(". ", len(b) // 2)
                cut = mid + 1 if mid > 0 else len(b) // 2
                out += [(t, b[:cut].strip()), (t + " (cont.)", b[cut:].strip())]
            else:
                out.append((t, b))
    if not out:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf, n = "", 1
        for p in paras:
            if len(buf) + len(p) > 700 and buf:
                out.append((f"Part {n}", buf)); n += 1; buf = p
            else:
                buf = (buf + "\n\n" + p).strip()
        if buf: out.append((f"Part {n}", buf))
    return out

def extract_topics(text: str) -> list[dict[str, Any]]:
    found = []
    for t in TOPICS:
        hits = sum(len(re.findall(rf"\b{re.escape(k)}\b", text, re.I)) for k in t["keywords"])
        if hits > 0:
            found.append(dict(id=t["id"], hits=hits, conf=round(hits / (hits + 2), 2)))
    return sorted(found, key=lambda x: -x["hits"])

def ingest_document(code: str, title: str, version: str, owner: str, body: str,
                    status: str = "pending", approver: str = "", approved_on: str = "",
                    created_on: str | None = None) -> tuple[str, dict[str, Any]]:
    created_on = created_on or now_iso()
    sections = split_sections(body)
    execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (code, code, title, version, status, owner, approver, approved_on, created_on, body, len(sections)))
    all_topics: dict[str, int] = {}
    for i, (sec, txt) in enumerate(sections, 1):
        tps = extract_topics(txt)
        for tp in tps: all_topics[tp["id"]] = all_topics.get(tp["id"], 0) + tp["hits"]
        execute("INSERT INTO chunks VALUES(?,?,?,?,?,?)",
                (f"C-{code}-{i:02d}", code, sec, i, txt, jdump(tps)))
    report = dict(chunks=len(sections),
                  topics=[dict(id=k, hits=v) for k, v in sorted(all_topics.items(), key=lambda x: -x[1])],
                  untagged=sum(1 for _, txt in sections if not extract_topics(txt)))
    log_event("ingest", owner, f"Ingested “{title}” ({code}) — {len(sections)} chunks, status {status}.", created_on)
    return code, report

def corpus_rows() -> list[dict[str, Any]]:
    return qrows("SELECT c.* FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='approved' ORDER BY c.id")

def corpus_sig(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256("|".join(r["id"] + r["text"] for r in rows).encode()).hexdigest()[:12]

@st.cache_resource(show_spinner=False)
def build_index(sig: str, texts: tuple[str, ...]) -> tuple[TfidfVectorizer, Any]:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform(list(texts))
    return vec, mat

def get_index():
    rows = corpus_rows()
    if not rows: return None, None, [], ""
    sig = corpus_sig(rows)
    vec, mat = build_index(sig, tuple(r["text"] for r in rows))
    return vec, mat, rows, sig

def retrieve(query: str, k: int = 5) -> list[dict[str, Any]]:
    vec, mat, rows, _ = get_index()
    if vec is None or not query.strip(): return []
    scores = linear_kernel(vec.transform([query]), mat)[0]
    order = np.argsort(-scores)[:k]
    return [{**rows[i], "score": float(scores[i])} for i in order if scores[i] > 0.01]

def grounding_score(query: str, chunk_id: str) -> float | None:
    vec, mat, rows, _ = get_index()
    if vec is None: return None
    pos = next((i for i, r in enumerate(rows) if r["id"] == chunk_id), None)
    if pos is None: return None
    return float(linear_kernel(vec.transform([query]), mat[pos])[0][0])

def find_evidence(fact_key: str) -> dict[str, Any] | None:
    for r in corpus_rows():
        if fact_key.lower() in r["text"].lower(): return r
    hits = retrieve(fact_key, 1)
    return hits[0] if hits else None

def fact_sentence(text: str, key: str) -> str:
    for s in re.split(r"(?<=[.!?])\s+", text):
        if key.lower() in s.lower():
            return s if len(s) <= 260 else s[:257] + "…"
    return text[:240] + ("…" if len(text) > 240 else "")

# ----------------------------------------------------------------------------
# Question generation (deterministic, seeded, source-grounded)
# ----------------------------------------------------------------------------
def _nudge(vals: list[float], correct: float) -> list[float]:
    out: list[float] = []
    for v in vals:
        while any(abs(v - c) < 1e-6 for c in [correct] + out):
            v = round(v * 1.13 + 0.7, 2)
        out.append(v)
    return out

def build_question(seed: dict[str, Any], topic: str, rng: random.Random, mix: str) -> dict[str, Any] | None:
    ev = find_evidence(seed["fact_key"])
    if ev is None: return None
    stem = seed["stem"]
    if seed["kind"] == "numeric":
        params = {k: rng.randrange(lo, hi + 1, stp) for k, (lo, hi, stp) in seed["params"].items()}
        stem = stem.format(**params)
        correct_v = float(seed["compute"](params))
        opts_v = [correct_v] + _nudge([float(x) for x in seed["distract"](correct_v, params)], correct_v)
        opts = [seed["fmt"].format(v=v) for v in opts_v]
    else:
        prefix = rng.choice(["", "", "According to the approved policy, ",
                             "Under the current training standard, ", "As stated in the source material, "])
        if prefix: stem = prefix + stem[0].lower() + stem[1:]
        opts = [seed["correct"]] + list(seed["distractors"])
    order = list(range(4)); rng.shuffle(order)
    options = [opts[i] for i in order]
    correct_idx = order.index(0)
    shift = {"Foundational": -0.4, "Advanced": 0.4}.get(mix, 0.0)
    diff = clamp(round(seed["diff"] + rng.uniform(-0.25, 0.25) + shift, 1), 1.0, 5.0)
    fact = fact_sentence(ev["text"], seed["fact_key"])
    explanation = f"{seed['why']} Source fact: “{fact}” — {ev['doc_id']} · {ev['section']}."
    return dict(id=uid("Q"), topic_id=topic, stem=stem, options=jdump(options), correct=correct_idx,
                difficulty=diff, bloom=seed["bloom"], kind=seed["kind"], evidence=jdump([ev["id"]]),
                explanation=explanation, status="pending", created_by="template-engine",
                created_on=now_iso(), reviewed_by="", review_note="", priority=0)

def generate_questions(topic: str, count: int, mix: str, seed_val: int, created_by: str,
                       status: str = "pending", reviewer: str = "") -> tuple[list[str], int]:
    rng = random.Random(seed_val)
    pool = SEEDS[topic]
    if mix == "Foundational": pool = [s for s in pool if s["diff"] <= 2.6] or pool
    if mix == "Advanced": pool = [s for s in pool if s["diff"] >= 2.9] or pool
    existing = {r["stem"] for r in qrows("SELECT stem FROM questions")}
    created: list[str] = []; skipped = 0; tries = 0
    while len(created) < count and tries < count * 14:
        tries += 1
        q = build_question(rng.choice(pool), topic, rng, mix)
        if q is None or q["stem"] in existing:
            skipped += 1; continue
        existing.add(q["stem"])
        q["status"] = status; q["created_by"] = created_by
        q["reviewed_by"] = reviewer if status == "approved" else ""
        execute("INSERT INTO questions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (q["id"], q["topic_id"], q["stem"], q["options"], q["correct"], q["difficulty"], q["bloom"],
                 q["kind"], q["evidence"], q["explanation"], q["status"], q["created_by"], q["created_on"],
                 q["reviewed_by"], q["review_note"], 0, 0, 0))
        created.append(q["id"])
    return created, skipped

# ----------------------------------------------------------------------------
# Learners, adaptive engine, stats
# ----------------------------------------------------------------------------
def get_learners() -> list[dict[str, Any]]:
    return qrows("SELECT * FROM learners ORDER BY is_user DESC, name")

def learner_name(lid: str) -> str:
    r = qone("SELECT name FROM learners WHERE id=?", (lid,))
    return r["name"] if r else lid

def get_theta(lid: str) -> dict[str, float]:
    r = qone("SELECT theta FROM learners WHERE id=?", (lid,))
    return jload(r["theta"], {}) if r else {}

def set_theta(lid: str, th: dict[str, float]) -> None:
    execute("UPDATE learners SET theta=? WHERE id=?", (jdump(th), lid))

def mastery_pct(theta: float) -> float: return 100 * sigmoid(theta)

def pick_question(lid: str, topic: str | None, rng: random.Random) -> dict[str, Any] | None:
    qs = qrows("SELECT * FROM questions WHERE status='approved'")
    if not qs: return None
    th = get_theta(lid)
    if topic in (None, "auto"):
        order = sorted(TOPICS, key=lambda t: th.get(t["id"], 0.0))
        topic = rng.choice(order[:3])["id"]
    cand = [q for q in qs if q["topic_id"] == topic] or qs
    attempted = {r["question_id"] for r in qrows(
        "SELECT question_id FROM attempts WHERE learner_id=? ORDER BY id DESC LIMIT 40", (lid,))}
    target = clamp(th.get(topic, 0.0) + 3.0, 1.0, 5.0)
    return max(cand, key=lambda q: -abs(q["difficulty"] - target)
               + (0.9 if q["id"] not in attempted else 0.0) + rng.uniform(0, 0.3))

def record_attempt(lid: str, q: dict[str, Any], chosen: int, conf: float | None,
                   seconds: float | None, mode: str, ts: str | None = None) -> dict[str, Any]:
    th = get_theta(lid); topic = q["topic_id"]; t = th.get(topic, 0.0)
    p = sigmoid(1.15 * (t - (q["difficulty"] - 3) * 0.9))
    ok = int(chosen == q["correct"])
    delta = 0.32 * (ok - p); nt = clamp(t + delta, -2.5, 2.5)
    th[topic] = round(nt, 4); set_theta(lid, th)
    ts = ts or now_iso()
    execute("INSERT INTO attempts(learner_id,question_id,topic_id,chosen,correct,confidence,seconds,mode,ts) "
            "VALUES(?,?,?,?,?,?,?,?,?)", (lid, q["id"], topic, chosen, ok, conf, seconds, mode, ts))
    execute("UPDATE questions SET times_served=times_served+1, times_correct=times_correct+? WHERE id=?", (ok, q["id"]))
    icon = "correctly" if ok else "incorrectly"
    log_event("attempt_correct" if ok else "attempt_wrong", learner_name(lid),
              f"{learner_name(lid)} answered {TOPIC_BY_ID[topic]['short']} {q['id']} {icon} "
              f"(mastery {mastery_pct(nt):.0f}%).", ts)
    return dict(ok=ok, p=p, delta=delta, before=mastery_pct(t), after=mastery_pct(nt), topic=topic)

def learner_stats(lid: str) -> dict[str, Any]:
    d = dfq("SELECT * FROM attempts WHERE learner_id=? ORDER BY ts", (lid,))
    th = get_theta(lid)
    mastery = {t["id"]: mastery_pct(th.get(t["id"], 0.0)) for t in TOPICS}
    n = len(d)
    if n == 0:
        return dict(n=0, acc=0.0, conf=0.0, brier=None, streak=0, best=0, secs=0.0,
                    coverage=0.0, recent=0.0, mastery=mastery, df=d)
    acc = 100 * d["correct"].mean()
    cd = d.dropna(subset=["confidence"])
    conf = float(cd["confidence"].mean()) if len(cd) else 0.0
    brier = float(((cd["confidence"] / 100 - cd["correct"]) ** 2).mean()) if len(cd) else None
    seq = d["correct"].tolist()
    streak = 0
    for v in reversed(seq):
        if v == 1: streak += 1
        else: break
    best = cur = 0
    for v in seq:
        cur = cur + 1 if v == 1 else 0
        best = max(best, cur)
    return dict(n=n, acc=float(acc), conf=conf, brier=brier, streak=streak, best=best,
                secs=float(d["seconds"].fillna(0).sum()), coverage=100 * d["topic_id"].nunique() / len(TOPICS),
                recent=100 * float(d.tail(20)["correct"].mean()), mastery=mastery, df=d)

def readiness_of(stats: dict[str, Any]) -> tuple[float, dict[str, float]]:
    m = float(np.mean(list(stats["mastery"].values()))) if stats["mastery"] else 0.0
    parts = dict(mastery=m, coverage=stats["coverage"], recent=stats["recent"])
    return round(0.5 * m + 0.3 * stats["coverage"] + 0.2 * stats["recent"], 1), parts

def eligible(lid: str) -> tuple[bool, float]:
    r, _ = readiness_of(learner_stats(lid))
    return (r >= 70.0 or lid in get_meta("elig_overrides", [])), r

# ----------------------------------------------------------------------------
# Live cohort simulation
# ----------------------------------------------------------------------------
def sim_tick(ticks: int) -> int:
    sims = [l for l in get_learners() if not l["is_user"]]
    pace = {p[0]: p[4] for p in PERSONAS}
    bias = {p[0]: (p[3] - 0.8) * 0.12 for p in PERSONAS}
    served = 0
    for _ in range(ticks):
        for L in sims:
            r = LIVE_RNG.random()
            if r < pace.get(L["id"], 0.8) * 0.09:
                q = pick_question(L["id"], "auto", LIVE_RNG)
                if q is None: continue
                th = get_theta(L["id"]).get(q["topic_id"], 0.0)
                p = clamp(sigmoid(1.15 * (th - (q["difficulty"] - 3) * 0.9)) + bias.get(L["id"], 0.0), 0.05, 0.97)
                ok = LIVE_RNG.random() < p
                chosen = q["correct"] if ok else LIVE_RNG.choice([i for i in range(4) if i != q["correct"]])
                conf = clamp(int(p * 100 + LIVE_RNG.gauss(0, 12)), 25, 95)
                secs = round(LIVE_RNG.lognormvariate(2.6, 0.45), 1)
                record_attempt(L["id"], q, chosen, conf, secs, "simulation")
                served += 1
            elif r < pace.get(L["id"], 0.8) * 0.09 + 0.012:
                doc = LIVE_RNG.choice(DOCS)
                log_event("read", L["name"], f"{L['name']} reviewed {doc['code']} · {LIVE_RNG.choice(doc['sections'])[0]}.")
        if LIVE_RNG.random() < 0.004:
            maybe_auto_credential()
    prune_events()
    if (qone("SELECT COUNT(*) c FROM attempts") or {"c": 0})["c"] > 6000:
        execute("DELETE FROM attempts WHERE id NOT IN (SELECT id FROM attempts ORDER BY id DESC LIMIT 5000)")
    return served

def maybe_auto_credential() -> None:
    for L in get_learners():
        if L["is_user"]: continue
        r, _ = readiness_of(learner_stats(L["id"]))
        if r >= 85 and not qone("SELECT id FROM credentials WHERE learner_id=? AND status='active'", (L["id"],)):
            qids = sample_blueprint(LIVE_RNG)
            n = len(qids); target = round(n * LIVE_RNG.uniform(0.84, 0.96))
            correct_set = set(LIVE_RNG.sample(qids, target))
            answers = {}
            for qid in qids:
                q = qone("SELECT * FROM questions WHERE id=?", (qid,))
                answers[qid] = q["correct"] if qid in correct_set else (q["correct"] + 1) % 4
            issue_exam_result(L["id"], qids, answers, simulated=1, auto=1,
                              started=(datetime.now() - timedelta(minutes=14)).isoformat(timespec="seconds"))
            return

# ----------------------------------------------------------------------------
# Certification engine
# ----------------------------------------------------------------------------
def sample_blueprint(rng: random.Random) -> list[str]:
    qs = qrows("SELECT * FROM questions WHERE status='approved'")
    used: set[str] = set(); out: list[str] = []
    for topic, want in BLUEPRINT.items():
        pool = [q for q in qs if q["topic_id"] == topic and q["id"] not in used]
        pool.sort(key=lambda q: abs(q["difficulty"] - 3.2) + rng.uniform(0, 0.6))
        for q in pool[:want]:
            out.append(q["id"]); used.add(q["id"])
    if len(out) < 12:
        rest = [q["id"] for q in qs if q["id"] not in used]
        rng.shuffle(rest)
        out += rest[:12 - len(out)]
    rng.shuffle(out)
    return out[:12]

def issue_exam_result(lid: str, qids: list[str], answers: dict[str, int], simulated: int = 0,
                      auto: int = 0, started: str | None = None, flags: list[str] | None = None,
                      exam_id: str | None = None, submitted: str | None = None) -> dict[str, Any]:
    eid = exam_id or uid("EX")
    started = started or now_iso()
    submitted = submitted or now_iso()
    n = len(qids); correct = 0; per: dict[str, list[int]] = {}
    for qid in qids:
        q = qone("SELECT * FROM questions WHERE id=?", (qid,))
        if q is None: continue
        ok = int(answers.get(qid, -1) == q["correct"])
        correct += ok
        row = per.setdefault(q["topic_id"], [0, 0]); row[0] += ok; row[1] += 1
        execute("INSERT INTO attempts(learner_id,question_id,topic_id,chosen,correct,confidence,seconds,mode,ts) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (lid, qid, q["topic_id"], answers.get(qid, -1), ok, None, None,
                                              "certification", submitted))
        execute("UPDATE questions SET times_served=times_served+1, times_correct=times_correct+? WHERE id=?", (ok, qid))
    score = round(100 * correct / max(n, 1), 1); passed = int(score >= PASS_MARK)
    if exam_id and qone("SELECT id FROM exams WHERE id=?", (exam_id,)):
        execute("UPDATE exams SET started=?, submitted=?, question_ids=?, answers=?, flags=?, score=?, passed=?, "
                "status='submitted', auto=?, simulated=? WHERE id=?",
                (started, submitted, jdump(qids), jdump(answers), jdump(flags or []), score, passed,
                 auto, simulated, exam_id))
    else:
        execute("INSERT INTO exams VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (eid, lid, started, submitted, jdump(qids), jdump(answers), jdump(flags or []),
                 score, passed, "submitted", auto, simulated))
    cred = None
    if passed:
        code = hashlib.sha256((eid + lid).encode()).hexdigest()[:12].upper()
        cred = dict(id=f"SBA-{code}", learner_id=lid, exam_id=eid, score=score, passed=1,
                    issued=submitted, status="active", verify=code,
                    note="Simulated cohort exam" if simulated else "Proctored checklist completed (demo)",
                    simulated=simulated)
        execute("INSERT INTO credentials VALUES(?,?,?,?,?,?,?,?,?,?)",
                (cred["id"], lid, eid, score, 1, submitted, "active", code, cred["note"], simulated))
        log_event("credential", learner_name(lid),
                  f"🎓 {learner_name(lid)} earned practice credential {cred['id']} ({score}%)"
                  + (" — simulated." if simulated else "."), submitted)
    log_event("exam", learner_name(lid),
              f"{learner_name(lid)} submitted certification attempt {eid}: {score}% — "
              f"{'PASS' if passed else 'not passed'}.", submitted)
    return dict(exam_id=eid, score=score, passed=bool(passed), correct=correct, n=n,
                per_topic=per, cred=cred, submitted=submitted)

def finalize_exam(auto: bool = False) -> None:
    exam = st.session_state.get("exam")
    if not exam or exam.get("submitted"): return
    res = issue_exam_result(exam["learner"], exam["qids"], exam["answers"],
                            auto=int(auto),
                            started=datetime.fromtimestamp(exam["start"]).isoformat(timespec="seconds"),
                            flags=exam["flags"], exam_id=exam["id"])
    exam["submitted"] = True; exam["result"] = res
    st.session_state.exam_force_submit = False
    st.toast(("⏱ Time expired — exam auto-submitted. " if auto else "📝 Exam submitted. ")
             + f"Score {res['score']}%.", icon="🎓" if res["passed"] else "📋")

def make_cert_html(cred: dict[str, Any], name: str, standalone: bool = False) -> str:
    body = f"""
<div class="bk-certcard">
  <div style="color:#93A4BF;font-size:11px;letter-spacing:.28em;">SMARTBANK ACADEMY · PRACTICE TRACK</div>
  <div class="t">✦ Certificate of Banking Knowledge ✦</div>
  <div style="color:#93A4BF;font-size:12px;margin-top:6px;">This certifies that</div>
  <div class="n">{esc(name)}</div>
  <div class="m">completed the Smart Banking Knowledge certification examination<br>
  with a score of <b style="color:#E8B44C">{cred['score']}%</b> (pass mark {PASS_MARK:.0f}%) on {date_s(cred['issued'])}<br>
  Blueprint: 12 items · AML · Capital · Credit · Liquidity · Payments · Conduct · OpRisk · Deposits<br>
  Examination reference: {esc(cred['exam_id'])}</div>
  <div class="v">VERIFY · {esc(cred['verify'])}</div>
  <div style="margin-top:14px;color:#B9C6DC;font-size:12px;font-style:italic;">
  Program Director, SmartBank Academy (synthetic demo authority)</div>
  <div class="d">⚠ This is a platform practice credential issued on synthetic training content.
  It is <b>not an officially recognized banking qualification</b>, licence or regulatory certification.</div>
</div>"""
    if not standalone: return body
    css = """body{background:#0A101F;font-family:Georgia,serif;margin:0;padding:40px;}
.bk-certcard{border:2px solid #B07E24;outline:1px solid #B07E24;outline-offset:5px;border-radius:6px;
 background:linear-gradient(180deg,#131F36,#0E1626);padding:40px;text-align:center;max-width:720px;margin:0 auto;color:#EAF0FA;}
.t{font-size:26px;color:#E8B44C;letter-spacing:.06em;}.n{font-size:34px;margin:12px 0;}
.m{color:#B9C6DC;font-size:14px;line-height:1.8;}.v{font-family:Consolas,monospace;color:#35C4C8;font-size:16px;letter-spacing:.14em;margin-top:12px;}
.d{margin-top:16px;font-size:12px;color:#F5D48F;border:1px solid rgba(245,165,36,.5);background:rgba(245,165,36,.07);border-radius:8px;padding:10px 14px;}"""
    return f"<!doctype html><html><head><meta charset='utf-8'><title>SmartBank Academy Certificate</title><style>{css}</style></head><body>{body}</body></html>"

# ----------------------------------------------------------------------------
# Seeding — realistic demo data so nothing is ever blank
# ----------------------------------------------------------------------------
def seed_if_empty() -> bool:
    if get_meta("schema") == 1: return False
    rng = random.Random(RUN_SEED)
    base = datetime.now()
    for t in TOPICS:
        execute("INSERT INTO topics VALUES(?,?,?,?,?,?)",
                (t["id"], t["name"], t["category"], t["desc"], "approved", jdump(t["keywords"])))
    for i, d in enumerate(DOCS):
        body = "\n\n".join(f"### {s}\n{b}" for s, b in d["sections"])
        ingest_document(d["code"], d["title"], d["version"], d["owner"], body, status="approved",
                        approver=d["approver"],
                        approved_on=(base - timedelta(days=30 - i)).isoformat(timespec="seconds"),
                        created_on=(base - timedelta(days=32 - i)).isoformat(timespec="seconds"))
        log_event("approve", d["approver"], f"Approved {d['code']} “{d['title']}” for the retrieval corpus.",
                  (base - timedelta(days=30 - i)).isoformat(timespec="seconds"))
    for i, t in enumerate(TOPICS):
        ids_a, _ = generate_questions(t["id"], 5, "Balanced", RUN_SEED + i * 17, "template-engine",
                                      status="approved", reviewer=SEED_REVIEWER)
        ids_p, _ = generate_questions(t["id"], 1, "Balanced", RUN_SEED + i * 31 + 7, "template-engine", status="pending")
        for qid in ids_a + ids_p:
            execute("UPDATE questions SET created_on=? WHERE id=?",
                    ((base - timedelta(days=20 - i, hours=rng.randint(0, 9))).isoformat(timespec="seconds"), qid))
        log_event("generate", "template-engine",
                  f"Generated 6 grounded questions for {t['name']} (5 approved, 1 pending review).",
                  (base - timedelta(days=20 - i)).isoformat(timespec="seconds"))
    execute("INSERT INTO learners VALUES(?,?,?,?,?,?)",
            ("you", "You (Demo Learner)", "Platform reviewer & learner", jdump(YOU_THETA), 1,
             (base - timedelta(days=14)).isoformat(timespec="seconds")))
    for lid, name, persona, base_th, _ in PERSONAS:
        th = {t["id"]: round(clamp(base_th + rng.uniform(-0.55, 0.55), -0.5, 2.2), 3) for t in TOPICS}
        execute("INSERT INTO learners VALUES(?,?,?,?,?,?)",
                (lid, name, persona, jdump(th), 0, (base - timedelta(days=rng.randint(10, 20))).isoformat(timespec="seconds")))
    approved = qrows("SELECT * FROM questions WHERE status='approved'")
    def seed_history(lid: str, th: dict[str, float], n: int, mode: str, evolve: bool) -> None:
        tids = [t["id"] for t in TOPICS]
        for i in range(n):
            topic = tids[i % len(tids)]
            cand = [q for q in approved if q["topic_id"] == topic]
            q = rng.choice(cand)
            t = th.get(topic, 0.0)
            p = sigmoid(1.15 * (t - (q["difficulty"] - 3) * 0.9))
            ok = int(rng.random() < p)
            chosen = q["correct"] if ok else rng.choice([j for j in range(4) if j != q["correct"]])
            conf = clamp(int(p * 100 + rng.gauss(0, 12)), 25, 95)
            ts = (base - timedelta(days=13 - (13 * i / n), hours=rng.uniform(0, 6))).isoformat(timespec="seconds")
            execute("INSERT INTO attempts(learner_id,question_id,topic_id,chosen,correct,confidence,seconds,mode,ts) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (lid, q["id"], topic, chosen, ok, conf, round(rng.lognormvariate(2.6, 0.45), 1), mode, ts))
            execute("UPDATE questions SET times_served=times_served+1, times_correct=times_correct+? WHERE id=?", (ok, q["id"]))
            if evolve:
                th[topic] = round(clamp(t + 0.32 * (ok - p), -2.5, 2.5), 4)
        if evolve: set_theta(lid, th)
    seed_history("you", dict(YOU_THETA), 26, "practice", evolve=False)
    for lid, _, _, _, _ in PERSONAS:
        seed_history(lid, get_theta(lid), rng.randint(16, 26), "simulation", evolve=True)
    def seed_exam(lid: str, days_ago: int, target_pct: float, revoke: bool = False) -> None:
        qids = sample_blueprint(rng); n = len(qids)
        target = round(n * target_pct / 100)
        correct_set = set(rng.sample(qids, target))
        answers = {}
        for qid in qids:
            q = qone("SELECT * FROM questions WHERE id=?", (qid,))
            answers[qid] = q["correct"] if qid in correct_set else (q["correct"] + 1) % 4
        started = (base - timedelta(days=days_ago, minutes=15)).isoformat(timespec="seconds")
        submitted = (base - timedelta(days=days_ago)).isoformat(timespec="seconds")
        res = issue_exam_result(lid, qids, answers, started=started, submitted=submitted)
        if res["cred"] and revoke:
            execute("UPDATE credentials SET status='revoked', note=? WHERE id=?",
                    ("Demo: proctoring flag (synthetic)", res["cred"]["id"]))
            log_event("revoke", INSTRUCTOR, f"Revoked credential {res['cred']['id']} — demo proctoring flag.",
                      (base - timedelta(days=days_ago - 1)).isoformat(timespec="seconds"))
    seed_exam("L-amara", 3, 91.7)
    seed_exam("L-liam", 8, 83.3, revoke=True)
    seed_exam("L-noah", 5, 66.7)
    ingest_document(DRAFT_DOC["code"], DRAFT_DOC["title"], DRAFT_DOC["version"], DRAFT_DOC["owner"],
                    DRAFT_DOC["body"], status="pending",
                    created_on=(base - timedelta(days=1, hours=3)).isoformat(timespec="seconds"))
    recent = qrows("SELECT a.ts, a.correct, a.topic_id, l.name, a.question_id FROM attempts a "
                   "JOIN learners l ON l.id=a.learner_id ORDER BY a.id DESC LIMIT 12")
    for r in recent:
        log_event("attempt_correct" if r["correct"] else "attempt_wrong", r["name"],
                  f"{r['name']} answered {TOPIC_BY_ID[r['topic_id']]['short']} {r['question_id']} "
                  f"{'correctly' if r['correct'] else 'incorrectly'} (seeded history).", r["ts"])
    set_meta("schema", 1); set_meta("run_seed", RUN_SEED)
    set_meta("seeded_at", now_iso()); set_meta("elig_overrides", []); set_meta("saved_views", [])
    prune_events()
    return True

# ----------------------------------------------------------------------------
# Streamlit helpers (version-tolerant width handling, themed components)
# ----------------------------------------------------------------------------
def w_button(label: str, key: str | None = None, kind: str = "secondary", disabled: bool = False,
             help: str | None = None, on_click: Callable | None = None, args: tuple | None = None) -> bool:
    kw = dict(key=key, type=kind, disabled=disabled, help=help, on_click=on_click, args=args)
    try: return st.button(label, width="stretch", **kw)
    except Exception: return st.button(label, use_container_width=True, **kw)

def w_submit(label: str, kind: str = "primary", key: str | None = None) -> bool:
    try: return st.form_submit_button(label, type=kind, width="stretch", key=key)
    except Exception: return st.form_submit_button(label, type=kind, use_container_width=True, key=key)

def w_download(label: str, data: Any, file_name: str, mime: str, key: str | None = None) -> bool:
    try: return st.download_button(label, data=data, file_name=file_name, mime=mime, key=key, width="stretch")
    except Exception: return st.download_button(label, data=data, file_name=file_name, mime=mime, key=key,
                                                use_container_width=True)

def w_plotly(fig: go.Figure, key: str | None = None) -> None:
    cfg = {"displayModeBar": False}
    try: st.plotly_chart(fig, width="stretch", config=cfg, key=key)
    except Exception: st.plotly_chart(fig, use_container_width=True, config=cfg, key=key)

def fig_base(fig: go.Figure, height: int = 260) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=34, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=MUTED, family="system-ui"), showlegend=False,
                      hoverlabel=dict(bgcolor=PANEL2, font_color=TEXT))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
    return fig

def badge(text: str, kind: str = "slate") -> str: return f'<span class="b b-{kind}">{esc(text)}</span>'

def topic_badge(tid: str) -> str:
    hues = {"aml": "gold", "cap": "teal", "crd": "violet", "liq": "green",
            "pay": "teal", "con": "amber", "ops": "red", "dep": "red"}
    return badge(TOPIC_BY_ID[tid]["name"], hues.get(tid, "slate"))

def status_badge(s: str) -> str:
    return badge(s, {"approved": "green", "pending": "amber", "rejected": "red",
                     "retired": "slate", "active": "green", "revoked": "red"}.get(s, "slate"))

def kpi(label: str, value: str, sub: str = "", white: bool = False) -> str:
    return (f'<div class="bk-kpi"><div class="l">{esc(label)}</div>'
            f'<div class="v{" w" if white else ""}">{value}</div><div class="s">{sub}</div></div>')

def banner(kind: str, html_body: str) -> None:
    st.markdown(f'<div class="bk-banner bk-{kind}">{html_body}</div>', unsafe_allow_html=True)

def html_table(headers: list[str], rows: list[list[str]], max_h: int = 420, hl: set[int] | None = None) -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = []
    for i, r in enumerate(rows):
        cls = ' class="hl"' if hl and i in hl else ""
        trs.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return (f'<div class="bk-tablewrap" style="max-height:{max_h}px"><table><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table></div>')

def mastery_row(name: str, pct: float) -> str:
    return (f'<div class="bk-mrow"><span class="n">{esc(name)}</span>'
            f'<span class="bk-bar"><i style="width:{clamp(pct,0,100):.0f}%"></i></span>'
            f'<span class="p">{pct:.0f}%</span></div>')

def diff_dots(d: float) -> str:
    f = int(round(d))
    return f'<span class="bk-dots">{"●" * f}<i>{"○" * (5 - f)}</i></span>'

def highlight(text: str, terms: list[str]) -> str:
    out = esc(text)
    for t in sorted(set(terms), key=len, reverse=True):
        if len(t) < 3: continue
        out = re.sub(re.escape(esc(t)), lambda m: f"<mark>{m.group(0)}</mark>", out, flags=re.I)
    return out

def evidence_panel(eids: list[str], terms: list[str], query: str | None = None) -> None:
    for eid in eids:
        ch = qone("SELECT * FROM chunks WHERE id=?", (eid,))
        if ch is None: continue
        doc = qone("SELECT * FROM documents WHERE id=?", (ch["doc_id"],))
        score = grounding_score(query, eid) if query else None
        score_html = ""
        if score is not None:
            score_html = (f'<span class="bk-score">grounding '
                          f'<span class="bk-bar" style="display:inline-block;width:70px;vertical-align:middle;">'
                          f'<i style="width:{clamp(score*100,4,100):.0f}%"></i></span> '
                          f'<b style="color:#35C4C8">{score*100:.0f}%</b></span>')
        retired = ' ' + badge("source retired", "red") if doc and doc["status"] != "approved" else ""
        st.markdown(
            f'<div class="bk-ev"><div class="h">{badge(ch["doc_id"], "gold")} '
            f'<span>§ {esc(ch["section"])}</span>{retired}{score_html}</div>'
            f'<div class="x">{highlight(ch["text"], terms)}</div></div>', unsafe_allow_html=True)

def goto(page: str, **presets: Any) -> Callable:
    def cb() -> None:
        st.session_state.page = page
        for k, v in presets.items(): st.session_state[k] = v
        if page == "Adaptive Practice":
            st.session_state.practice_q = None; st.session_state.practice_feedback = None
    return cb

def page_header() -> None:
    ss = st.session_state
    live = ss.get("sim_running", True)
    exam_on = bool(ss.get("exam")) and not ss["exam"].get("submitted")
    icon = ('<svg width="30" height="30" viewBox="0 0 24 24" fill="none">'
            '<path d="M12 2 2 8h20L12 2z" fill="#E8B44C"/><rect x="4" y="9" width="2.4" height="8" fill="#E8B44C"/>'
            '<rect x="8.6" y="9" width="2.4" height="8" fill="#B07E24"/><rect x="13" y="9" width="2.4" height="8" fill="#E8B44C"/>'
            '<rect x="17.6" y="9" width="2.4" height="8" fill="#B07E24"/><rect x="2" y="18" width="20" height="2.4" fill="#E8B44C"/></svg>')
    chips = (f'<span class="bk-chip"><span class="bk-dot{"" if live else " off"}"></span>'
             f'{"LIVE SIMULATION" if live else "SIMULATION PAUSED"}</span>'
             f'<span class="bk-chip">👤 {esc(learner_name(ss.active_learner))}</span>'
             f'<span class="bk-chip">🔌 OFFLINE RAG · NO API KEYS</span>')
    if exam_on: chips += '<span class="bk-chip" style="border-color:#5F51B3;color:#9D8CFF">🎓 EXAM IN PROGRESS</span>'
    st.markdown(
        f'<div class="bk-enter" style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;">'
        f'<div style="display:flex;gap:12px;align-items:center;">{icon}'
        f'<div><div class="bk-eyebrow">Smart Banking Knowledge Certification Platform</div>'
        f'<div class="bk-brand">SmartBank <b>Academy</b></div></div></div>'
        f'<div style="text-align:right">{chips}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="bk-ribbon">⚠️ <span>{DISCLAIMER}</span></div>', unsafe_allow_html=True)

def section_title(eyebrow: str, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="bk-enter" style="margin:14px 0 4px"><div class="bk-eyebrow">{esc(eyebrow)}</div>'
                f'<h2 style="margin:0">{esc(title)}</h2>'
                + (f'<p style="color:#93A4BF;margin:4px 0 0">{esc(sub)}</p>' if sub else "") + "</div>",
                unsafe_allow_html=True)

def tape_html() -> str:
    evs = qrows("SELECT * FROM events ORDER BY id DESC LIMIT 14")
    items = "".join(f'<span>{EVENT_ICON.get(e["kind"], "•")} {esc(e["message"])} '
                    f'<b>{clock(e["ts"])}</b></span>' for e in evs) or "<span>Awaiting activity…</span>"
    paused = "" if st.session_state.get("sim_running", True) else " paused"
    return f'<div class="bk-tape{paused}"><div class="bk-tape-inner">{items}{items}</div></div>'

def empty_card(msg: str) -> None:
    st.markdown(f'<div class="bk-empty">{msg}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Fragments — live overview heartbeat & exam timer
# ----------------------------------------------------------------------------
def _live_block() -> None:
    ss = st.session_state
    if ss.get("sim_running", True):
        sim_tick(max(1, int(2 * ss.get("sim_speed", 1.0))))
    total = (qone("SELECT COUNT(*) c FROM attempts") or {"c": 0})["c"]
    active = (qone("SELECT COUNT(DISTINCT learner_id) c FROM attempts WHERE ts>=?",
                   ((datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds"),)) or {"c": 0})["c"]
    last50 = dfq("SELECT correct FROM attempts ORDER BY id DESC LIMIT 50")
    live_acc = 100 * float(last50["correct"].mean()) if len(last50) else 0.0
    approved = (qone("SELECT COUNT(*) c FROM questions WHERE status='approved'") or {"c": 0})["c"]
    creds = (qone("SELECT COUNT(*) c FROM credentials WHERE status='active'") or {"c": 0})["c"]
    board = []
    for L in get_learners():
        stt = learner_stats(L["id"]); r, _ = readiness_of(stt)
        board.append((L, stt, r))
    board.sort(key=lambda x: -x[2])
    avg_r = float(np.mean([b[2] for b in board])) if board else 0.0
    st.markdown('<div class="bk-kpis">'
                + kpi("Active learners · 24h", fmt_int(active), "cohort + you")
                + kpi("Questions served", fmt_int(total), "all modes", white=True)
                + kpi("Live accuracy", fmt_pct(live_acc), "last 50 answers")
                + kpi("Approved questions", fmt_int(approved), "in retrieval-grounded bank", white=True)
                + kpi("Avg readiness", fmt_pct(avg_r), "exam gate ≥ 70%")
                + kpi("Active credentials", fmt_int(creds), "practice track only", white=True)
                + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown('<div class="bk-eyebrow">Live activity feed</div>', unsafe_allow_html=True)
        evs = qrows("SELECT * FROM events ORDER BY id DESC LIMIT 9")
        feed = "".join(f'<div class="bk-feed-item"><span class="t">{clock(e["ts"])}</span>'
                       f'<span>{EVENT_ICON.get(e["kind"], "•")}</span><span>{esc(e["message"])}</span></div>' for e in evs)
        st.markdown(f'<div class="bk-card" style="margin-top:2px"><div class="bk-feed">{feed}</div></div>',
                    unsafe_allow_html=True)
        if w_button("⏸ Pause simulation" if ss.get("sim_running", True) else "▶ Resume simulation",
                    key="live_pause"):
            ss.sim_running = not ss.get("sim_running", True)
            log_event("system", "operator", f"Simulation {'resumed' if ss.sim_running else 'paused'} by operator.")
            st.rerun()
        st.caption(f"Auto-tick every 2s · speed {ss.get('sim_speed', 1.0):g}× · seed {RUN_SEED}")
    with c2:
        d = dfq("SELECT correct FROM attempts ORDER BY id DESC LIMIT 60")
        if len(d):
            y = (d["correct"][::-1].rolling(10, min_periods=1).mean() * 100).tolist()
            fig = go.Figure(go.Scatter(y=y, mode="lines", line=dict(color=TEAL, width=2.5),
                                       fill="tozeroy", fillcolor="rgba(53,196,200,.10)"))
            fig.add_trace(go.Scatter(x=[len(y) - 1], y=[y[-1]], mode="markers",
                                     marker=dict(color=GOLD, size=9)))
            fig.update_yaxes(range=[0, 105], title=None)
            fig.update_xaxes(title=None, showticklabels=False)
            fig_base(fig, 170)
            st.markdown('<div class="bk-eyebrow">Rolling cohort accuracy · last 60 answers</div>', unsafe_allow_html=True)
            w_plotly(fig, key="live_spark")
        st.markdown('<div class="bk-eyebrow">Readiness leaderboard</div>', unsafe_allow_html=True)
        rows, hl = [], set()
        for i, (L, stt, r) in enumerate(board[:6]):
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else f"{i+1}"
            if L["is_user"]: hl.add(i)
            rows.append([medal, esc(L["name"]) + (" " + badge("you", "gold") if L["is_user"] else ""),
                         fmt_int(stt["n"]), fmt_pct(stt["acc"]),
                         f'<span class="bk-bar" style="display:inline-block;width:80px;vertical-align:middle;">'
                         f'<i style="width:{r:.0f}%"></i></span> <b style="color:#E8B44C">{r:.0f}%</b>'])
        st.markdown(html_table(["#", "Learner", "Answers", "Acc", "Readiness"], rows, max_h=250, hl=hl),
                    unsafe_allow_html=True)

def _exam_timer() -> None:
    exam = st.session_state.get("exam")
    if not exam or exam.get("submitted"): return
    total = EXAM_MINUTES * 60
    remain = exam["start"] + total - time.time()
    if remain <= 0:
        st.session_state.exam_force_submit = True
        st.rerun()
    m, s = divmod(int(remain), 60)
    tone = GOLD if remain > 120 else RED
    st.markdown(f'<div style="display:flex;gap:10px;align-items:center;">'
                f'<span class="bk-chip" style="border-color:{tone};color:{tone};font-size:14px;font-weight:800;">'
                f'⏱ {m:02d}:{s:02d}</span><span style="flex:1"><span class="bk-bar">'
                f'<i style="width:{clamp(100*remain/total,0,100):.0f}%"></i></span></span></div>',
                unsafe_allow_html=True)

if hasattr(st, "fragment"):
    live_block = st.fragment(run_every=2)(_live_block)
    exam_timer = st.fragment(run_every=1)(_exam_timer)
else:
    live_block = _live_block
    exam_timer = _exam_timer

# ----------------------------------------------------------------------------
# PAGE: Live Overview (auto-running demo)
# ----------------------------------------------------------------------------
def page_overview() -> None:
    ss = st.session_state
    section_title("Live demo · auto-running", "Cohort Operations Overview",
                  "Realistic demo data loaded at launch; the synthetic cohort is already practicing. Interact anywhere.")
    st.markdown(tape_html(), unsafe_allow_html=True)
    live_block()
    if not hasattr(st, "fragment"):
        if w_button("⏵ Advance simulation", key="adv_sim"):
            sim_tick(6); st.rerun()
    st.markdown('<div class="bk-eyebrow" style="margin-top:14px">Jump into the workflow</div>', unsafe_allow_html=True)
    pend = (qone("SELECT COUNT(*) c FROM questions WHERE status='pending'") or {"c": 0})["c"]
    you_r, _ = readiness_of(learner_stats("you"))
    cards = [
        ("🎯 Adaptive practice",
         f"Your readiness is <b style='color:#E8B44C'>{you_r:.0f}%</b>. The engine targets your weakest topics with source-grounded feedback.",
         "Start practicing →", goto("Adaptive Practice")),
        ("🧑‍🏫 Instructor review",
         f"<b style='color:#F5A524'>{pend} generated questions</b> await approval. Nothing reaches learners without review.",
         "Open review queue →", goto("Instructor Review")),
        ("🎓 Certification",
         f"Timed 12-item blueprint exam · pass mark {PASS_MARK:.0f}%. Credentials are practice-track only.",
         "Certification desk →", goto("Certification")),
    ]
    cols = st.columns(3)
    for i, (title, body, btn, cb) in enumerate(cards):
        with cols[i]:
            st.markdown(f'<div class="bk-card bk-enter"><h4 style="margin:0 0 6px">{title}</h4>'
                        f'<p style="font-size:13px;margin:0 0 10px">{body}</p></div>', unsafe_allow_html=True)
            w_button(btn, key=f"qa_{i}", on_click=cb, kind="primary")
    st.markdown('<div class="bk-eyebrow" style="margin-top:10px">Cohort mastery by topic</div>', unsafe_allow_html=True)
    means = []
    learners = get_learners()
    for t in TOPICS:
        vals = [get_theta(L["id"]).get(t["id"], 0.0) for L in learners]
        means.append(float(np.mean([mastery_pct(v) for v in vals])) if vals else 0.0)
    fig = go.Figure(go.Bar(y=[t["short"] for t in TOPICS], x=means, orientation="h",
                           marker_color=CHART8, text=[f"{v:.0f}%" for v in means],
                           textposition="outside", textfont=dict(color=TEXT)))
    fig.update_xaxes(range=[0, 105])
    fig_base(fig, 300)
    w_plotly(fig, key="ov_mastery")
    with st.expander("🎬 Demo guide, fast-forward & engine transparency"):
        steps = [("1 · Ingest", "Learning Library", "Upload or load the sample draft; watch topic extraction."),
                 ("2 · Extract", "Topics & Coverage", "Keyword-taxonomy extraction with coverage heatmap."),
                 ("3 · Generate", "Question Factory", "Seeded, retrieval-grounded question batches."),
                 ("4 · Review", "Instructor Review", "Edit, approve, reject — with undo."),
                 ("5 · Practice", "Adaptive Practice", "Answer, get cited explanations, watch mastery move."),
                 ("6 · Certify", "Certification", "Timed exam, credential registry, verification & revocation.")]
        tcols = st.columns(3)
        for i, (lbl, page, desc) in enumerate(steps):
            with tcols[i % 3]:
                st.caption(desc)
                w_button(lbl, key=f"tour_{i}", on_click=goto(page))
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if w_button("⏩ Fast-forward cohort (+120 simulated answers)", key="ff"):
                n = sim_tick(120); st.toast(f"Fast-forwarded: {n} simulated answers recorded.", icon="⏩"); st.rerun()
        with c2:
            w_download("🎬 Export demo storyboard (record your live video)", storyboard_md(),
                       "smartbank_demo_storyboard.md", "text/markdown", key="sb_story")
        st.markdown(
            "**About the engine (honest by design).** Retrieval is real: TF-IDF (1–2 gram) sparse embeddings over "
            "approved chunks with cosine scoring. Generation is a deterministic, seeded template engine standing in "
            "for a local LLM, so every explanation quotes an approved source with a citation and a live grounding "
            "score. The production blueprint maps to **FastAPI + PostgreSQL + React + local LLM/embeddings**; this "
            "single-file build delivers the identical workflow on **Streamlit + SQLite**, fully offline, zero API keys. "
            "All content is synthetic; practice scores are not officially recognized qualifications.")

def storyboard_md() -> str:
    return """# SmartBank Academy — Live Demo Storyboard (2 min)
Record with any screen-capture tool while running `streamlit run app.py`.
The app auto-loads realistic demo data and starts the cohort simulation on launch — no blank screens.

0:00 — Land on Live Overview. Point at the scrolling activity tape, ticking KPIs, live feed and leaderboard.
0:15 — Learning Library → Retrieval playground. Run the default CET1 query; show scored passages + extractive grounded answer.
0:30 — Load sample submission; show the extraction report; jump to Instructor Review and approve the draft document.
0:45 — Question Factory: generate 6 AML questions (seed shown); preview evidence grounding; open review queue; edit one option and approve; reject another and Undo.
1:05 — Adaptive Practice: answer one question with confidence; show verdict, cited source fact, grounding bar, mastery delta and calibration note.
1:25 — Progress & Analytics: radar, accuracy trend, calibration chart, Brier score; export JSON report.
1:40 — Certification: start the timed exam, answer a few, submit; show credential card, verification lookup and registry; revoke via admin.
1:55 — Close on the persistent disclaimer: practice scores ≠ officially recognized qualifications. Synthetic content, offline, no API keys.
"""

# ----------------------------------------------------------------------------
# PAGE: Learning Library
# ----------------------------------------------------------------------------
def page_library() -> None:
    section_title("Approved material ingestion", "Learning Library",
                  "Only instructor-approved documents enter the retrieval corpus. Uploads land in the review queue.")
    vec, mat, rows, sig = get_index()
    docs = qrows("SELECT * FROM documents ORDER BY created_on DESC")
    n_appr = sum(1 for d in docs if d["status"] == "approved")
    n_pend = sum(1 for d in docs if d["status"] == "pending")
    vocab = len(vec.vocabulary_) if vec else 0
    st.markdown('<div>' + "".join([
        f'<span class="bk-chip">📗 {n_appr} approved docs</span>',
        f'<span class="bk-chip">🕓 {n_pend} pending review</span>',
        f'<span class="bk-chip">🧩 {len(rows)} indexed chunks</span>',
        f'<span class="bk-chip">🧮 {vocab:,} embedding dims (TF-IDF)</span>',
        f'<span class="bk-chip">🔏 corpus #{sig}</span>']) + "</div>", unsafe_allow_html=True)
    tab_ingest, tab_corpus, tab_search = st.tabs(["📥 Ingest material", "📗 Corpus browser", "🔎 Retrieval playground"])
    with tab_ingest:
        with st.form("ingest_form"):
            c1, c2, c3 = st.columns([1, 2, 1])
            code = c1.text_input("Document code", value="SB-GEN-301", key="ing_code")
            title = c2.text_input("Title", value="New Training Module", key="ing_title")
            version = c3.text_input("Version", value="v1.0-draft", key="ing_ver")
            owner = st.text_input("Owning team", value="Training & Capability", key="ing_owner")
            up = st.file_uploader("Approved-format source (.txt / .md, headings with ###)", type=["txt", "md"],
                                  key="ing_file")
            if w_submit("Submit for instructor review", key="ing_submit"):
                if up is None:
                    banner("warn", "Attach a .txt or .md file first — or use the sample submission below.")
                elif qone("SELECT id FROM documents WHERE id=?", (code.strip(),)):
                    banner("bad", f"Document code <b>{esc(code)}</b> already exists. Choose a unique code.")
                else:
                    body = up.getvalue().decode("utf-8", errors="replace")
                    if len(body.strip()) < 200:
                        banner("bad", "Source too short (minimum 200 characters) for meaningful chunking.")
                    else:
                        _, rep = ingest_document(code.strip(), title.strip() or "Untitled", version.strip(),
                                                 owner.strip(), body, status="pending")
                        st.session_state.lib_report = rep
                        st.toast("📥 Ingested — pending instructor approval.", icon="📥")
                        st.rerun()
        if w_button("✨ Load sample submission (Digital Onboarding Controls)", key="ing_sample"):
            if qone("SELECT id FROM documents WHERE id=?", (SAMPLE_UPLOAD["code"],)):
                st.toast("Sample already submitted — check the review queue.", icon="ℹ️")
            else:
                _, rep = ingest_document(SAMPLE_UPLOAD["code"], SAMPLE_UPLOAD["title"], SAMPLE_UPLOAD["version"],
                                         SAMPLE_UPLOAD["owner"], SAMPLE_UPLOAD["body"], status="pending")
                st.session_state.lib_report = rep
                st.toast("📥 Sample draft ingested — pending review.", icon="📥"); st.rerun()
        rep = st.session_state.get("lib_report")
        if rep:
            chips = " ".join(badge(f"{TOPIC_BY_ID[t['id']]['short']} · {t['hits']} hits", "teal") for t in rep["topics"])
            banner("ok", f"<div><b>Extraction report</b> — {rep['chunks']} chunks · untagged: {rep['untagged']}<br>"
                         f"{chips or badge('no taxonomy hits — instructor will triage', 'amber')}</div>")
            w_button("Open instructor review →", key="lib_goto_rev", on_click=goto("Instructor Review"), kind="primary")
    with tab_corpus:
        c1, c2 = st.columns([2, 1])
        search = c1.text_input("Search documents", key="lib_search", placeholder="code or title…")
        stat = c2.selectbox("Status", ["all", "approved", "pending", "rejected", "retired"], key="lib_stat")
        shown = [d for d in docs if (stat == "all" or d["status"] == stat)
                 and (not search or search.lower() in (d["code"] + d["title"]).lower())]
        if not shown: empty_card("No documents match — adjust search or status.")
        cols = st.columns(2)
        for i, d in enumerate(shown):
            with cols[i % 2]:
                chs = qrows("SELECT * FROM chunks WHERE doc_id=? ORDER BY ordinal", (d["id"],))
                tids = sorted({tp["id"] for ch in chs for tp in jload(ch["topics"], [])})
                chips = " ".join(badge(TOPIC_BY_ID[t]["short"], "teal") for t in tids)
                appr = f" · approved by {esc(d['approved_by'])} on {date_s(d['approved_on'])}" if d["approved_on"] else ""
                st.markdown(f'<div class="bk-card"><div>{badge(d["code"], "gold")} {status_badge(d["status"])} '
                            f'{badge(d["version"], "slate")}</div>'
                            f'<h4 style="margin:8px 0 4px">{esc(d["title"])}</h4>'
                            f'<div style="font-size:12px;color:#93A4BF">{len(chs)} chunks · owner {esc(d["owner"])}{appr}</div>'
                            f'<div style="margin-top:6px">{chips}</div></div>', unsafe_allow_html=True)
                with st.expander(f"Read sections · {d['code']}"):
                    for ch in chs:
                        tps = jload(ch["topics"], [])
                        conf = ", ".join(f"{TOPIC_BY_ID[t['id']]['short']} {t['conf']*100:.0f}%" for t in tps) or "untagged"
                        st.markdown(f"**§ {ch['section']}**  \n{ch['text']}")
                        st.caption(f"{ch['id']} · extraction: {conf}")
    with tab_search:
        st.caption("Real retrieval over approved chunks: TF-IDF sparse embeddings + cosine similarity. "
                   "The extractive answer quotes the best-matching sentence with its citation.")
        q = st.text_input("Query the corpus", key="lib_q",
                          value="What is the minimum CET1 ratio including the capital conservation buffer?")
        k = st.slider("Passages to retrieve", 3, 8, 5, key="lib_k")
        if w_button("🔎 Retrieve & ground", key="lib_go", kind="primary"):
            st.session_state.lib_results = retrieve(q, k)
            st.session_state.lib_query = q
        res = st.session_state.get("lib_results")
        if res is not None:
            if not res:
                banner("warn", "No approved passage matched. Approve more material or broaden the query.")
            else:
                top = res[0]
                terms = [w for w in re.findall(r"[A-Za-z0-9\-]{3,}", st.session_state.lib_query)]
                best = max(re.split(r"(?<=[.!?])\s+", top["text"]),
                           key=lambda s: sum(1 for w in terms if w.lower() in s.lower()))
                banner("cert", f"<div><b>Extractive answer · grounded</b> "
                               f"{badge(top['doc_id'], 'gold')} § {esc(top['section'])} · similarity "
                               f"<b style='color:#35C4C8'>{top['score']*100:.0f}%</b><br>"
                               f"<span style='font-style:italic'>“{highlight(best, terms)}”</span></div>")
                for r in res:
                    matched = [w for w in terms if w.lower() in r["text"].lower()][:6]
                    st.markdown(
                        f'<div class="bk-ev"><div class="h">{badge(r["doc_id"], "gold")} § {esc(r["section"])} '
                        f'<span class="bk-score"><span class="bk-bar" style="display:inline-block;width:80px;vertical-align:middle;">'
                        f'<i style="width:{clamp(r["score"]*100,4,100):.0f}%"></i></span> '
                        f'<b style="color:#35C4C8">{r["score"]*100:.0f}%</b></span>'
                        + " ".join(badge(m, "slate") for m in matched) + "</div>"
                        f'<div class="x">{highlight(r["text"], terms)}</div></div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PAGE: Topics & Coverage
# ----------------------------------------------------------------------------
def page_topics() -> None:
    section_title("Knowledge topic extraction", "Topics & Coverage",
                  "Curated banking taxonomy + keyword extraction with per-chunk confidence. Coverage drives the exam blueprint.")
    chunks = qrows("SELECT * FROM chunks")
    tagged = sum(1 for c in chunks if jload(c["topics"], []))
    qs = qrows("SELECT topic_id, status, difficulty FROM questions")
    st.markdown('<div class="bk-kpis">'
                + kpi("Taxonomy topics", str(len(TOPICS)), "curated + approved")
                + kpi("Chunks tagged", f"{tagged}/{len(chunks)}", f"{100*tagged/max(len(chunks),1):.0f}% coverage", white=True)
                + kpi("Question bank", str(len(qs)), "all statuses")
                + kpi("Blueprint weight", str(sum(BLUEPRINT.values())), "certification items", white=True)
                + "</div>", unsafe_allow_html=True)
    learners = get_learners()
    cols = st.columns(2)
    for i, t in enumerate(TOPICS):
        nch = sum(1 for c in chunks if any(tp["id"] == t["id"] for tp in jload(c["topics"], [])))
        appr = sum(1 for q in qs if q["topic_id"] == t["id"] and q["status"] == "approved")
        pend = sum(1 for q in qs if q["topic_id"] == t["id"] and q["status"] == "pending")
        md = np.mean([q["difficulty"] for q in qs if q["topic_id"] == t["id"]]) if any(q["topic_id"] == t["id"] for q in qs) else 0
        coh = float(np.mean([mastery_pct(get_theta(L["id"]).get(t["id"], 0.0)) for L in learners]))
        bp_badge = badge("blueprint ×" + str(BLUEPRINT[t["id"]]), "violet")
        with cols[i % 2]:
            st.markdown(f'<div class="bk-card"><div>{badge(t["category"], "slate")} {bp_badge}</div>'
                        f'<h4 style="margin:8px 0 2px">{esc(t["name"])}</h4>'
                        f'<p style="font-size:13px;color:#B9C6DC;margin:0 0 8px">{esc(t["desc"])}</p>'
                        f'<div style="font-size:12px;color:#93A4BF">{nch} chunks · {appr} approved / {pend} pending questions · '
                        f'mean difficulty {md:.1f}</div>'
                        + mastery_row("Cohort mastery", coh)
                        + '<div>' + " ".join(badge(k, "slate") for k in t["keywords"][:6]) + "</div></div>",
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1: w_button("🎯 Practice", key=f"tp_pr_{t['id']}", on_click=goto("Adaptive Practice", practice_topic=t["id"]))
            with c2: w_button("🛠️ Generate", key=f"tp_gn_{t['id']}", on_click=goto("Question Factory", factory_topic=t["id"]))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="bk-eyebrow">Coverage: chunks vs approved questions</div>', unsafe_allow_html=True)
        names = [t["short"] for t in TOPICS]
        nch = [sum(1 for c in chunks if any(tp["id"] == t["id"] for tp in jload(c["topics"], []))) for t in TOPICS]
        nap = [sum(1 for q in qs if q["topic_id"] == t["id"] and q["status"] == "approved") for t in TOPICS]
        fig = go.Figure()
        fig.add_bar(x=names, y=nch, name="Chunks", marker_color=GOLD)
        fig.add_bar(x=names, y=nap, name="Approved Qs", marker_color=TEAL)
        fig.update_layout(showlegend=True, legend=dict(font=dict(color=MUTED)), barmode="group")
        fig_base(fig, 300); w_plotly(fig, key="tp_cov")
    with c2:
        st.markdown('<div class="bk-eyebrow">Bank density · topic × difficulty</div>', unsafe_allow_html=True)
        z = [[sum(1 for q in qs if q["topic_id"] == t["id"] and q["status"] == "approved"
                  and int(round(q["difficulty"])) == d) for d in range(1, 6)] for t in TOPICS]
        fig = go.Figure(go.Heatmap(z=z, x=[f"D{d}" for d in range(1, 6)], y=[t["short"] for t in TOPICS],
                                   colorscale=[[0, PANEL], [1, GOLD]], showscale=False,
                                   texttemplate="%{z}", textfont=dict(color=TEXT)))
        fig_base(fig, 300); w_plotly(fig, key="tp_heat")
    with st.expander("🔬 Extraction method & confidence"):
        st.markdown("Each chunk is scanned against the curated keyword taxonomy (word-boundary, case-insensitive). "
                    "Hits per topic yield a confidence of `hits / (hits + 2)`; untagged chunks are flagged for instructor "
                    "triage. Only **approved** documents feed retrieval, generation grounding and the exam blueprint. "
                    "In the production blueprint this stage is a local embedding model + LLM topic tagger; the demo uses "
                    "the deterministic extractor so results are reproducible with zero downloads.")

# ----------------------------------------------------------------------------
# PAGE: Question Factory
# ----------------------------------------------------------------------------
def page_factory() -> None:
    section_title("Grounded question generation", "Question Factory",
                  "Seeded template engine + retrieval grounding. New items are always born **pending** — instructors gate everything.")
    ss = st.session_state
    ss.setdefault("factory_topic", "aml")
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        ss.factory_topic_w = ss.factory_topic
        st.selectbox("Topic", [t["id"] for t in TOPICS], format_func=lambda x: TOPIC_BY_ID[x]["name"],
                     key="factory_topic_w",
                     on_change=lambda: setattr(ss, "factory_topic", ss.factory_topic_w))
    count = c2.slider("Batch size", 1, 12, 6, key="fac_count")
    mix = c3.selectbox("Difficulty mix", ["Balanced", "Foundational", "Advanced"], key="fac_mix")
    seed_val = c4.number_input("RNG seed (reproducible)", min_value=0, max_value=99999999,
                               value=RUN_SEED, step=1, key="fac_seed")
    ground = st.toggle("Ground every item via retrieval evidence", value=True, key="fac_ground",
                       help="On: each item cites a retrieved source chunk. Off is disabled in this governance build.")
    if not ground:
        banner("warn", "Ungrounded generation is disabled by policy — every question must carry a source citation.")
    if w_button("🛠️ Generate batch → review queue", key="fac_go", kind="primary", disabled=not ground):
        ids, skipped = generate_questions(ss.factory_topic, count, mix, int(seed_val), INSTRUCTOR, status="pending")
        ss.factory_batch = ids
        log_event("generate", INSTRUCTOR,
                  f"Generated {len(ids)} {TOPIC_BY_ID[ss.factory_topic]['short']} questions "
                  f"(mix {mix}, seed {seed_val}); {skipped} duplicates skipped.")
        st.toast(f"🛠️ {len(ids)} generated · {skipped} duplicates skipped.", icon="🛠️")
    batch = ss.get("factory_batch") or []
    if batch:
        st.markdown(f'<div class="bk-eyebrow">Latest batch · {len(batch)} items pending review</div>', unsafe_allow_html=True)
        for qid in batch[:4]:
            q = qone("SELECT * FROM questions WHERE id=?", (qid,))
            if q is None: continue
            opts = jload(q["options"], [])
            ol = "".join(f'<div style="font-size:13px;margin:3px 0;color:{"#7CE7BE" if i==q["correct"] else "#B9C6DC"}">'
                         f'{"✓ " if i==q["correct"] else ""}{chr(65+i)} · {esc(o)}</div>' for i, o in enumerate(opts))
            st.markdown(f'<div class="bk-card"><div>{topic_badge(q["topic_id"])} {badge(q["kind"], "slate")} '
                        f'{badge(q["bloom"], "slate")} {diff_dots(q["difficulty"])} {status_badge(q["status"])}</div>'
                        f'<div class="bk-stem" style="font-size:16px">{esc(q["stem"])}</div>{ol}</div>',
                        unsafe_allow_html=True)
            evidence_panel(jload(q["evidence"], []), re.findall(r"[A-Za-z0-9\-]{4,}", q["stem"])[:8], query=q["stem"])
        w_button("Open review queue →", key="fac_rev", on_click=goto("Instructor Review"), kind="primary")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown('<div class="bk-eyebrow">Bank by status</div>', unsafe_allow_html=True)
        counts = {s: (qone("SELECT COUNT(*) c FROM questions WHERE status=?", (s,)) or {"c": 0})["c"]
                  for s in ["approved", "pending", "rejected"]}
        fig = go.Figure(go.Pie(labels=list(counts), values=list(counts.values()), hole=0.62,
                               marker=dict(colors=[GREEN, AMBER, RED]), textfont=dict(color=TEXT),
                               textinfo="label+value"))
        fig_base(fig, 260); w_plotly(fig, key="fac_donut")
    with c2:
        st.markdown('<div class="bk-eyebrow">Generation log</div>', unsafe_allow_html=True)
        evs = qrows("SELECT * FROM events WHERE kind='generate' ORDER BY id DESC LIMIT 8")
        st.markdown(html_table(["When", "Actor", "Detail"],
                               [[date_s(e["ts"]) + " " + clock(e["ts"]), esc(e["actor"]), esc(e["message"])] for e in evs],
                               max_h=260), unsafe_allow_html=True)
    with st.expander("⚙️ How generation stays grounded & reproducible"):
        st.markdown("- Every seed template is anchored to a **literal fact sentence** in an approved chunk; evidence is "
                    "located by exact match with retrieval fallback.\n"
                    "- Numeric items sample parameters from bounded ranges, compute the correct answer, and build "
                    "plausible distractors from common mistakes (dropped factor, inverted ratio, wrong compounding).\n"
                    "- The batch RNG seed makes runs **bit-for-bit reproducible**; duplicate stems are skipped.\n"
                    "- Concept items vary phrasing prefixes; option order is shuffled per item.\n"
                    "- In production this template layer is replaced by a local LLM constrained to the same evidence "
                    "contract — the review gate and citation schema are unchanged.")

# ----------------------------------------------------------------------------
# PAGE: Adaptive Practice
# ----------------------------------------------------------------------------
def page_practice() -> None:
    section_title("Adaptive practice · unofficial scores", "Adaptive Practice",
                  "Elo-style ability tracking picks items near your level; every verdict cites the approved source.")
    ss = st.session_state
    lid = ss.active_learner
    ss.setdefault("practice_topic", "auto")
    ss.setdefault("practice_session", dict(answered=0, correct=0, streak=0, best=0, goal=10))
    c1, c2, c3 = st.columns([1.6, 1, 1])
    with c1:
        ss.practice_topic_w = ss.practice_topic
        st.selectbox("Focus", ["auto"] + [t["id"] for t in TOPICS],
                     format_func=lambda x: "Auto — weakest first" if x == "auto" else TOPIC_BY_ID[x]["name"],
                     key="practice_topic_w", on_change=lambda: (
                         setattr(ss, "practice_topic", ss.practice_topic_w),
                         ss.update(practice_q=None, practice_feedback=None)))
    with c2:
        goal = st.selectbox("Session goal", [5, 10, 15], index=[5, 10, 15].index(ss.practice_session["goal"]),
                            key="prac_goal")
        ss.practice_session["goal"] = goal
    with c3:
        if w_button("↺ New session", key="prac_reset"):
            ss.practice_session = dict(answered=0, correct=0, streak=0, best=0, goal=goal)
            ss.practice_q = None; ss.practice_feedback = None; st.rerun()
    if not qrows("SELECT id FROM questions WHERE status='approved' LIMIT 1"):
        banner("warn", "No approved questions yet — generate a batch and approve it in Instructor Review.")
        w_button("Open Question Factory →", key="pr_fac", on_click=goto("Question Factory"))
        return
    if ss.get("practice_q") is None and ss.get("practice_feedback") is None:
        ss.practice_q = pick_question(lid, ss.practice_topic, LIVE_RNG)
    left, right = st.columns([1.7, 1])
    with left:
        fb = ss.get("practice_feedback")
        q = ss.get("practice_q")
        if fb is None and q:
            opts = jload(q["options"], [])
            st.markdown(f'<div class="bk-card bk-enter"><div>{topic_badge(q["topic_id"])} '
                        f'{badge(q["kind"], "slate")} {badge(q["bloom"], "slate")} {diff_dots(q["difficulty"])} '
                        f'{badge("practice · unofficial", "amber")}</div>'
                        f'<div class="bk-stem">{esc(q["stem"])}</div>'
                        f'<div style="font-size:11px;color:#7C8DA9">{q["id"]} · served {q["times_served"]}× · '
                        f'bank accuracy {100*q["times_correct"]/max(q["times_served"],1):.0f}%</div></div>',
                        unsafe_allow_html=True)
            with st.form(f"prac_form_{q['id']}"):
                choice = st.radio("Your answer", list(range(4)),
                                  format_func=lambda i: f"{chr(65+i)} · {opts[i]}", index=None,
                                  key=f"prac_opt_{q['id']}", label_visibility="collapsed")
                conf = st.slider("How confident are you?", 25, 95, 60, step=5, key=f"prac_conf_{q['id']}")
                submitted = w_submit("Submit answer", key=f"prac_sub_{q['id']}")
            if submitted:
                if choice is None:
                    banner("warn", "Select an option first — or reveal the answer below (counts as a miss).")
                else:
                    t0 = time.time()
                    info = record_attempt(lid, q, choice, conf, round(time.time() - t0 + 8.0, 1), "practice")
                    sess = ss.practice_session
                    sess["answered"] += 1; sess["correct"] += info["ok"]
                    sess["streak"] = sess["streak"] + 1 if info["ok"] else 0
                    sess["best"] = max(sess["best"], sess["streak"])
                    ss.practice_feedback = dict(qid=q["id"], chosen=choice, conf=conf, **info)
                    st.rerun()
            if w_button("👁 Reveal answer (counts as a miss)", key=f"prac_rev_{q['id']}"):
                info = record_attempt(lid, q, -1, 25, 5.0, "practice")
                sess = ss.practice_session
                sess["answered"] += 1; sess["streak"] = 0
                ss.practice_feedback = dict(qid=q["id"], chosen=-1, conf=25, **info)
                st.rerun()
        elif fb:
            q = qone("SELECT * FROM questions WHERE id=?", (fb["qid"],))
            opts = jload(q["options"], [])
            ok = fb["ok"]
            st.markdown(f'<div class="bk-verdict {"ok" if ok else "no"}">'
                        + ("✅ Correct — well grounded." if ok else
                           f'❌ Not quite. Correct answer: <b>{chr(65+q["correct"])} · {esc(opts[q["correct"]])}</b>')
                        + "</div>", unsafe_allow_html=True)
            st.markdown(f'<div class="bk-card"><div class="bk-eyebrow">Source-grounded explanation</div>'
                        f'<p style="font-size:14px;line-height:1.6">{esc(q["explanation"])}</p></div>',
                        unsafe_allow_html=True)
            evidence_panel(jload(q["evidence"], []), re.findall(r"[A-Za-z0-9\-]{4,}", q["stem"])[:8], query=q["stem"])
            brier_i = (fb["conf"] / 100 - ok) ** 2
            cal = ("well calibrated" if abs(fb["conf"] / 100 - fb["p"]) < 0.15 else
                   "over-confident" if fb["conf"] / 100 > fb["p"] else "under-confident")
            st.markdown(
                f'<div style="font-size:12.5px;color:#93A4BF;margin:6px 0">'
                f'Model expected <b style="color:#35C4C8">{fb["p"]*100:.0f}%</b> success · you said '
                f'<b style="color:#E8B44C">{fb["conf"]}%</b> ({cal}) · Brier item {brier_i:.2f} · '
                f'{TOPIC_BY_ID[fb["topic"]]["short"]} mastery {fb["before"]:.0f}% → '
                f'<b style="color:#E8B44C">{fb["after"]:.0f}%</b> (Δθ {fb["delta"]:+.2f})</div>',
                unsafe_allow_html=True)
            if w_button("Next question →", key="prac_next", kind="primary"):
                ss.practice_feedback = None
                ss.practice_q = pick_question(lid, ss.practice_topic, LIVE_RNG)
                st.rerun()
    with right:
        sess = ss.practice_session
        acc = 100 * sess["correct"] / max(sess["answered"], 1)
        st.markdown(f'<div class="bk-card"><div class="bk-eyebrow">This session</div>'
                    f'<div style="font-size:30px;font-weight:800;color:#E8B44C">{sess["answered"]}'
                    f'<span style="font-size:15px;color:#93A4BF"> / {sess["goal"]} goal</span></div>'
                    f'<div style="font-size:13px;color:#B9C6DC">accuracy {acc:.0f}% · streak 🔥 {sess["streak"]} '
                    f'(best {sess["best"]})</div>'
                    f'<div class="bk-bar" style="margin-top:8px"><i style="width:{clamp(100*sess["answered"]/sess["goal"],0,100):.0f}%"></i></div></div>',
                    unsafe_allow_html=True)
        if sess["answered"] >= sess["goal"]:
            banner("ok", "🎉 Session goal met — keep going or head to the certification desk.")
        stt = learner_stats(lid); r, parts = readiness_of(stt)
        st.markdown('<div class="bk-card"><div class="bk-eyebrow">Mastery — weakest first</div>'
                    + "".join(mastery_row(TOPIC_BY_ID[k]["short"], v)
                              for k, v in sorted(stt["mastery"].items(), key=lambda x: x[1])[:5])
                    + f'<div style="margin-top:10px;font-size:13px">Certification readiness '
                      f'<b style="color:#E8B44C;font-size:18px">{r:.0f}%</b> '
                      f'<span style="color:#7C8DA9">(gate ≥ 70%)</span></div></div>', unsafe_allow_html=True)
        w_button("🎓 Certification desk →", key="pr_cert", on_click=goto("Certification"))
        st.caption("Practice attempts update ability estimates; they never issue qualifications.")

# ----------------------------------------------------------------------------
# PAGE: Progress & Analytics
# ----------------------------------------------------------------------------
def page_progress() -> None:
    lid = st.session_state.active_learner
    section_title("Progress tracking", f"Progress & Analytics — {learner_name(lid)}",
                  "Accuracy, calibration, coverage and readiness. Seeded demo history is included and labeled.")
    stt = learner_stats(lid)
    if stt["n"] == 0:
        empty_card("No attempts yet — start an adaptive practice session."); return
    r, parts = readiness_of(stt)
    brier = f"{stt['brier']:.3f}" if stt["brier"] is not None else "—"
    st.markdown('<div class="bk-kpis">'
                + kpi("Attempts", fmt_int(stt["n"]), "practice + simulation + exams")
                + kpi("Accuracy", fmt_pct(stt["acc"]), f"recent-20: {stt['recent']:.0f}%", white=True)
                + kpi("Avg confidence", fmt_pct(stt["conf"], 0), f"Brier {brier}")
                + kpi("Best streak", str(stt["best"]), f"current {stt['streak']}", white=True)
                + kpi("Study time", f"{stt['secs']/60:.0f} min", "answer time on task")
                + kpi("Readiness", fmt_pct(r), f"mastery {parts['mastery']:.0f} · coverage {parts['coverage']:.0f}", white=True)
                + "</div>", unsafe_allow_html=True)
    if lid == "you":
        st.caption("Includes clearly-labeled seeded demo history so the dashboard is populated on first launch.")
    d = stt["df"].copy()
    d["roll"] = d["correct"].rolling(15, min_periods=1).mean() * 100
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="bk-eyebrow">Accuracy trend (rolling 15) vs confidence</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=d["roll"].tolist(), mode="lines", name="Accuracy", line=dict(color=GOLD, width=2.5)))
        fig.add_trace(go.Scatter(y=d["confidence"].tolist(), mode="markers", name="Confidence",
                                 marker=dict(color=TEAL, size=4, opacity=0.55)))
        fig.update_yaxes(range=[0, 105])
        fig.update_layout(showlegend=True, legend=dict(font=dict(color=MUTED)))
        fig_base(fig, 270); w_plotly(fig, key="pg_trend")
    with c2:
        st.markdown('<div class="bk-eyebrow">Topic mastery radar</div>', unsafe_allow_html=True)
        names = [TOPIC_BY_ID[t["id"]]["short"] for t in TOPICS]
        vals = [stt["mastery"][t["id"]] for t in TOPICS]
        fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself",
                                        line=dict(color=GOLD, width=2), fillcolor="rgba(232,180,76,.16)"))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(range=[0, 100], gridcolor=LINE, tickfont=dict(color=MUTED, size=9)),
                                     angularaxis=dict(gridcolor=LINE, tickfont=dict(color=TEXT, size=11))))
        fig_base(fig, 270); w_plotly(fig, key="pg_radar")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="bk-eyebrow">Calibration — confidence vs realized accuracy</div>', unsafe_allow_html=True)
        cd = d.dropna(subset=["confidence"])
        if len(cd):
            bins = pd.cut(cd["confidence"], [0, 40, 55, 70, 85, 100],
                          labels=["≤40", "41–55", "56–70", "71–85", "86–100"])
            g = cd.groupby(bins, observed=False)["correct"].agg(["mean", "count"])
            xs = g.index.astype(str).tolist(); ys = (g["mean"] * 100).fillna(0).tolist()
            mids = [30, 48, 63, 78, 93]
            fig = go.Figure()
            fig.add_bar(x=xs, y=ys, marker_color=GOLD, text=[f"n={int(c)}" for c in g["count"]],
                        textposition="outside", textfont=dict(color=MUTED))
            fig.add_trace(go.Scatter(x=xs, y=mids, mode="lines", line=dict(color=MUTED, dash="dash", width=1.5),
                                     name="ideal"))
            fig.update_yaxes(range=[0, 105])
            fig_base(fig, 270); w_plotly(fig, key="pg_cal")
        else:
            empty_card("No confidence-rated attempts yet.")
    with c2:
        st.markdown('<div class="bk-eyebrow">Accuracy by item difficulty</div>', unsafe_allow_html=True)
        qd = dfq("SELECT id, difficulty FROM questions")
        j = d.merge(qd, left_on="question_id", right_on="id", how="left")
        j["bucket"] = j["difficulty"].round().clip(1, 5)
        g = j.groupby("bucket")["correct"].mean() * 100
        fig = go.Figure(go.Bar(x=[f"D{int(b)}" for b in g.index], y=g.tolist(), marker_color=TEAL,
                               text=[f"{v:.0f}%" for v in g], textposition="outside", textfont=dict(color=TEXT)))
        fig.update_yaxes(range=[0, 110])
        fig_base(fig, 270); w_plotly(fig, key="pg_diff")
    st.markdown('<div class="bk-eyebrow">Attempt log — search, filter, sort</div>', unsafe_allow_html=True)
    f1, f2, f3, f4, f5 = st.columns([1.2, 1, 1, 1, 1.4])
    ft = f1.selectbox("Topic", ["all"] + [t["id"] for t in TOPICS],
                      format_func=lambda x: "All topics" if x == "all" else TOPIC_BY_ID[x]["short"], key="pg_ft")
    fm = f2.selectbox("Mode", ["all", "practice", "simulation", "certification"], key="pg_fm")
    fo = f3.selectbox("Outcome", ["all", "correct", "incorrect"], key="pg_fo")
    fs = f4.selectbox("Sort", ["Newest", "Oldest", "Confidence ↓"], key="pg_fs")
    fq = f5.text_input("Search stem / id", key="pg_fq", placeholder="e.g. CET1")
    log = dfq("SELECT a.*, q.stem FROM attempts a JOIN questions q ON q.id=a.question_id "
              "WHERE a.learner_id=? ORDER BY a.ts", (lid,))
    if ft != "all": log = log[log["topic_id"] == ft]
    if fm != "all": log = log[log["mode"] == fm]
    if fo != "all": log = log[log["correct"] == (1 if fo == "correct" else 0)]
    if fq:
        log = log[log["stem"].str.contains(fq, case=False, regex=False)
                  | log["question_id"].str.contains(fq, case=False, regex=False)]
    if fs == "Newest": log = log.sort_values("ts", ascending=False)
    elif fs == "Oldest": log = log.sort_values("ts")
    else: log = log.sort_values("confidence", ascending=False, na_position="last")
    rows = [[date_s(r["ts"]) + " " + clock(r["ts"]), badge(TOPIC_BY_ID[r["topic_id"]]["short"], "slate"),
             esc(r["stem"][:70]) + ("…" if len(r["stem"]) > 70 else ""),
             "✅" if r["correct"] else "❌",
             f'{r["confidence"]:.0f}%' if pd.notna(r["confidence"]) else "—",
             badge(r["mode"], "violet" if r["mode"] == "certification" else "slate")]
            for _, r in log.head(60).iterrows()]
    st.markdown(html_table(["When", "Topic", "Item", "Result", "Conf", "Mode"], rows, max_h=380)
                if rows else '<div class="bk-empty">No attempts match the filters.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        w_download("⬇ Attempts CSV (filtered)", log.to_csv(index=False).encode(), "attempts.csv", "text/csv", key="pg_csv")
    with c2:
        report = dict(generated_at=now_iso(), learner=learner_name(lid), seed=RUN_SEED,
                      engine=dict(retrieval="TF-IDF 1-2gram cosine", generation="deterministic templates v1",
                                  adaptive="logistic Elo, K=0.32"),
                      stats={k: (round(v, 3) if isinstance(v, float) else v)
                             for k, v in stt.items() if k not in ("df", "mastery")},
                      mastery={k: round(v, 1) for k, v in stt["mastery"].items()},
                      readiness=r, readiness_parts={k: round(v, 1) for k, v in parts.items()},
                      disclaimer="Practice metrics only — not an officially recognized qualification.")
        w_download("⬇ Progress report JSON", json.dumps(report, indent=2), "progress_report.json",
                   "application/json", key="pg_json")
    with c3:
        weak = sorted(stt["mastery"].items(), key=lambda x: x[1])[0][0]
        w_button(f"🎯 Train weakest: {TOPIC_BY_ID[weak]['short']} →", key="pg_weak",
                 on_click=goto("Adaptive Practice", practice_topic=weak))

# ----------------------------------------------------------------------------
# PAGE: Instructor Review
# ----------------------------------------------------------------------------
def page_review() -> None:
    section_title("Human-in-the-loop governance", "Instructor Review",
                  "Approve, edit, reject or retire. Every decision is audited; destructive actions offer undo.")
    ss = st.session_state
    undo = ss.get("last_undo")
    if undo:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f'<div class="bk-banner bk-warn">↩️ Last action: {esc(undo["label"])} — undo available.</div>',
                    unsafe_allow_html=True)
        with c2:
            if w_button("Undo", key="undo_btn"):
                for tid in undo["ids"]:
                    if undo["type"] == "question":
                        execute("UPDATE questions SET status='pending', reviewed_by='', review_note='' WHERE id=?", (tid,))
                    else:
                        execute("UPDATE documents SET status=? WHERE id=?", (undo["restore"], tid))
                log_event("system", INSTRUCTOR, f"Undid: {undo['label']}")
                ss.last_undo = None; st.toast("Undo applied.", icon="↩️"); st.rerun()
    t_queue, t_docs, t_audit, t_people = st.tabs(["🗳 Question queue", "📄 Document approvals", "🧾 Audit log", "👥 Learner oversight"])
    with t_queue:
        views = get_meta("saved_views", [])
        v1, v2, v3 = st.columns([1.4, 1, 1])
        view_names = ["—"] + [v["name"] for v in views]
        pick = v1.selectbox("Saved view", view_names, key="rv_view")
        with v2:
            if w_button("Apply view", key="rv_apply") and pick != "—":
                v = next(x for x in views if x["name"] == pick)
                ss.rv_status = v["status"]; ss.rv_topic = v["topic"]; ss.rv_sort = v["sort"]; ss.rv_search = v["search"]
                st.rerun()
        with v3:
            new_name = st.text_input("Save current as", key="rv_savename", placeholder="view name")
        f1, f2, f3, f4 = st.columns([1, 1.2, 1, 1.4])
        status = f1.selectbox("Status", ["pending", "approved", "rejected", "all"], key="rv_status")
        topic = f2.selectbox("Topic", ["all"] + [t["id"] for t in TOPICS],
                             format_func=lambda x: "All topics" if x == "all" else TOPIC_BY_ID[x]["name"], key="rv_topic")
        sort = f3.selectbox("Sort", ["Newest", "Oldest", "Difficulty ↓", "Priority"], key="rv_sort")
        search = f4.text_input("Search stems", key="rv_search", placeholder="keyword…")
        if w_button("💾 Save view", key="rv_save") and new_name.strip():
            views = [v for v in views if v["name"] != new_name.strip()]
            views.append(dict(name=new_name.strip(), status=status, topic=topic, sort=sort, search=search))
            set_meta("saved_views", views); st.toast("View saved.", icon="💾"); st.rerun()
        qs = qrows("SELECT * FROM questions")
        if status != "all": qs = [q for q in qs if q["status"] == status]
        if topic != "all": qs = [q for q in qs if q["topic_id"] == topic]
        if search: qs = [q for q in qs if search.lower() in q["stem"].lower()]
        qs.sort(key=lambda q: (q["created_on"],), reverse=(sort == "Newest"))
        if sort == "Difficulty ↓": qs.sort(key=lambda q: -q["difficulty"])
        if sort == "Priority": qs.sort(key=lambda q: (-q["priority"], q["created_on"]))
        pend_ids = [q["id"] for q in qs if q["status"] == "pending"]
        c1, c2 = st.columns([1.4, 2])
        with c1:
            if w_button(f"🛡️ Approve all filtered pending ({len(pend_ids)})", key="rv_bulk",
                        disabled=not pend_ids, kind="primary"):
                for qid in pend_ids:
                    execute("UPDATE questions SET status='approved', reviewed_by=? WHERE id=?", (INSTRUCTOR, qid))
                log_event("approve", INSTRUCTOR, f"Bulk-approved {len(pend_ids)} questions.")
                ss.last_undo = dict(type="question", ids=pend_ids, label=f"bulk approval of {len(pend_ids)} questions")
                st.toast(f"🛡️ {len(pend_ids)} approved.", icon="🛡️"); st.rerun()
        c2.caption(f"{len(qs)} items match · showing first {min(len(qs), ss.get('rv_limit', 8))}")
        if not qs:
            empty_card("Queue clear for these filters ✨ — generate more in the Question Factory.")
        for q in qs[:ss.get("rv_limit", 8)]:
            opts = jload(q["options"], [])
            ol = "".join(f'<div style="font-size:13px;margin:3px 0;color:{"#7CE7BE" if i==q["correct"] else "#B9C6DC"}">'
                         f'{"✓ " if i==q["correct"] else ""}{chr(65+i)} · {esc(o)}</div>' for i, o in enumerate(opts))
            pr_badge = badge("priority " + str(q["priority"]), "slate")
            st.markdown(f'<div class="bk-card"><div>{topic_badge(q["topic_id"])} {status_badge(q["status"])} '
                        f'{badge(q["kind"], "slate")} {diff_dots(q["difficulty"])} {pr_badge}</div>'
                        f'<div class="bk-stem" style="font-size:16px">{esc(q["stem"])}</div>{ol}'
                        f'<div style="font-size:12px;color:#7C8DA9;margin-top:6px">{esc(q["explanation"])}</div></div>',
                        unsafe_allow_html=True)
            evidence_panel(jload(q["evidence"], []), [], query=q["stem"])
            pc1, pc2, _ = st.columns([1, 1, 4])
            with pc1:
                if w_button("▲ Priority", key=f"pr_up_{q['id']}"):
                    execute("UPDATE questions SET priority=priority+1 WHERE id=?", (q["id"],)); st.rerun()
            with pc2:
                if w_button("▼", key=f"pr_dn_{q['id']}"):
                    execute("UPDATE questions SET priority=priority-1 WHERE id=?", (q["id"],)); st.rerun()
            with st.expander(f"✏️ Edit & decide · {q['id']}"):
                with st.form(f"rev_form_{q['id']}"):
                    st.text_area("Stem", value=q["stem"], key=f"rev_stem_{q['id']}", height=90)
                    for i in range(4):
                        st.text_input(f"Option {chr(65+i)}", value=opts[i], key=f"rev_o{i}_{q['id']}")
                    cc1, cc2 = st.columns([1, 1])
                    cc1.radio("Correct option", list(range(4)), index=q["correct"],
                              format_func=lambda i: chr(65 + i), horizontal=True, key=f"rev_c_{q['id']}")
                    cc2.slider("Difficulty", 1.0, 5.0, float(q["difficulty"]), 0.1, key=f"rev_d_{q['id']}")
                    st.text_input("Review note", value=q["review_note"], key=f"rev_n_{q['id']}")
                    b1, b2 = st.columns(2)
                    with b1: approve = w_submit("🛡️ Approve (with edits)", key=f"rev_ok_{q['id']}")
                    with b2: reject = w_submit("🚫 Reject", kind="secondary", key=f"rev_no_{q['id']}")
                if approve or reject:
                    new_opts = [st.session_state[f"rev_o{i}_{q['id']}"].strip() for i in range(4)]
                    new_stem = st.session_state[f"rev_stem_{q['id']}"].strip()
                    if len(new_stem) < 10 or any(not o for o in new_opts) or len(set(new_opts)) < 4:
                        banner("bad", "Validation failed: stem ≥ 10 chars and four distinct non-empty options required.")
                    else:
                        stt_new = "approved" if approve else "rejected"
                        execute("UPDATE questions SET stem=?, options=?, correct=?, difficulty=?, review_note=?, "
                                "status=?, reviewed_by=? WHERE id=?",
                                (new_stem, jdump(new_opts), int(st.session_state[f"rev_c_{q['id']}"]),
                                 float(st.session_state[f"rev_d_{q['id']}"]),
                                 st.session_state[f"rev_n_{q['id']}"], stt_new, INSTRUCTOR, q["id"]))
                        log_event("approve" if approve else "reject", INSTRUCTOR,
                                  f"{stt_new.capitalize()} {q['id']} ({TOPIC_BY_ID[q['topic_id']]['short']}).")
                        if reject:
                            ss.last_undo = dict(type="question", ids=[q["id"]], label=f"rejection of {q['id']}")
                        st.toast("Decision recorded.", icon="🛡️" if approve else "🚫"); st.rerun()
        if len(qs) > ss.get("rv_limit", 8):
            if w_button("Load more", key="rv_more"):
                ss.rv_limit = ss.get("rv_limit", 8) + 8; st.rerun()
    with t_docs:
        pend = qrows("SELECT * FROM documents WHERE status='pending'")
        if not pend: empty_card("No documents awaiting approval.")
        for d in pend:
            chs = qrows("SELECT * FROM chunks WHERE doc_id=? ORDER BY ordinal", (d["id"],))
            tids = sorted({tp["id"] for ch in chs for tp in jload(ch["topics"], [])})
            st.markdown(f'<div class="bk-card"><div>{badge(d["code"], "gold")} {status_badge("pending")} '
                        f'{badge(d["version"], "slate")}</div><h4 style="margin:8px 0 4px">{esc(d["title"])}</h4>'
                        f'<div style="font-size:12px;color:#93A4BF">{len(chs)} chunks · owner {esc(d["owner"])} · '
                        f'submitted {date_s(d["created_on"])}</div><div style="margin-top:6px">'
                        + " ".join(badge(TOPIC_BY_ID[t]["short"], "teal") for t in tids) + "</div></div>",
                        unsafe_allow_html=True)
            with st.expander("Preview sections"):
                for ch in chs: st.markdown(f"**§ {ch['section']}**  \n{ch['text']}")
            c1, c2, _ = st.columns([1, 1, 2])
            with c1:
                if w_button("🛡️ Approve document", key=f"doc_ok_{d['id']}", kind="primary"):
                    execute("UPDATE documents SET status='approved', approved_by=?, approved_on=? WHERE id=?",
                            (INSTRUCTOR, now_iso(), d["id"]))
                    log_event("approve", INSTRUCTOR, f"Approved document {d['code']} — now in retrieval corpus.")
                    st.toast(f"🛡️ {d['code']} approved — index rebuilt.", icon="🛡️"); st.rerun()
            with c2:
                if w_button("🚫 Reject", key=f"doc_no_{d['id']}"):
                    execute("UPDATE documents SET status='rejected' WHERE id=?", (d["id"],))
                    log_event("reject", INSTRUCTOR, f"Rejected document {d['code']}.")
                    ss.last_undo = dict(type="document", ids=[d["id"]], restore="pending",
                                        label=f"rejection of {d['code']}")
                    st.toast("Rejected — undo available.", icon="🚫"); st.rerun()
        st.markdown('<div class="bk-eyebrow" style="margin-top:12px">Approved corpus — retirement</div>', unsafe_allow_html=True)
        for d in qrows("SELECT * FROM documents WHERE status='approved' ORDER BY code"):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"{badge(d['code'], 'gold')} {esc(d['title'])} "
                        f"<span style='color:#7C8DA9;font-size:12px'>· {d['sections_count']} sections</span>",
                        unsafe_allow_html=True)
            with c2:
                if w_button("Retire", key=f"doc_ret_{d['id']}"):
                    execute("UPDATE documents SET status='retired' WHERE id=?", (d["id"],))
                    log_event("retire", INSTRUCTOR, f"Retired {d['code']} — removed from retrieval; citations flagged.")
                    ss.last_undo = dict(type="document", ids=[d["id"]], restore="approved",
                                        label=f"retirement of {d['code']}")
                    st.toast("Retired — undo available.", icon="🗄️"); st.rerun()
        for d in qrows("SELECT * FROM documents WHERE status='retired'"):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"{badge(d['code'], 'slate')} {esc(d['title'])} {status_badge('retired')}", unsafe_allow_html=True)
            with c2:
                if w_button("Restore", key=f"doc_res_{d['id']}"):
                    execute("UPDATE documents SET status='approved' WHERE id=?", (d["id"],))
                    log_event("approve", INSTRUCTOR, f"Restored {d['code']} to corpus.")
                    st.toast("Restored.", icon="🛡️"); st.rerun()
    with t_audit:
        kinds = ["all"] + sorted({e["kind"] for e in qrows("SELECT DISTINCT kind FROM events")})
        c1, c2 = st.columns([1, 2])
        fk = c1.selectbox("Kind", kinds, key="au_kind")
        fs = c2.text_input("Search", key="au_search", placeholder="actor, code, message…")
        evs = qrows("SELECT * FROM events ORDER BY id DESC LIMIT 400")
        if fk != "all": evs = [e for e in evs if e["kind"] == fk]
        if fs: evs = [e for e in evs if fs.lower() in (e["actor"] + e["message"]).lower()]
        st.markdown(html_table(["When", "Kind", "Actor", "Message"],
                               [[date_s(e["ts"]) + " " + clock(e["ts"]),
                                 badge(e["kind"], "slate"), esc(e["actor"]), esc(e["message"])] for e in evs[:120]],
                               max_h=440), unsafe_allow_html=True)
        w_download("⬇ Audit CSV", pd.DataFrame(evs).to_csv(index=False).encode(), "audit_log.csv",
                   "text/csv", key="au_csv")
        st.caption("Retention: latest 600 events; attempts pruned beyond 5,000 rows / 30-day window on reseed.")
    with t_people:
        rows = []
        for L in get_learners():
            stt = learner_stats(L["id"]); r, _ = readiness_of(stt)
            ok, _ = eligible(L["id"])
            ncred = (qone("SELECT COUNT(*) c FROM credentials WHERE learner_id=? AND status='active'",
                          (L["id"],)) or {"c": 0})["c"]
            rows.append([esc(L["name"]), esc(L["persona"]), fmt_int(stt["n"]), fmt_pct(stt["acc"]),
                         f"{r:.0f}%", badge("eligible", "green") if ok else badge("practice more", "amber"),
                         str(ncred)])
        st.markdown(html_table(["Learner", "Persona", "Attempts", "Acc", "Readiness", "Exam gate", "Credentials"],
                               rows, max_h=320), unsafe_allow_html=True)
        overrides = get_meta("elig_overrides", [])
        c1, c2, c3 = st.columns([2, 1, 1])
        target = c1.selectbox("Learner", [L["id"] for L in get_learners()], format_func=learner_name, key="ov_target")
        with c2:
            if w_button("Grant exam override", key="ov_grant"):
                if target not in overrides: overrides.append(target)
                set_meta("elig_overrides", overrides)
                log_event("system", INSTRUCTOR, f"Granted certification eligibility override to {learner_name(target)}.")
                st.toast("Override granted.", icon="🛡️"); st.rerun()
        with c3:
            if w_button("Remove override", key="ov_remove"):
                overrides = [x for x in overrides if x != target]
                set_meta("elig_overrides", overrides)
                log_event("system", INSTRUCTOR, f"Removed eligibility override for {learner_name(target)}.")
                st.toast("Override removed.", icon="🗑️"); st.rerun()
        st.caption("Overrides are audited governance exceptions to the ≥70% readiness gate.")

# ----------------------------------------------------------------------------
# PAGE: Certification
# ----------------------------------------------------------------------------
def debrief(qids: list[str], answers: dict[str, int]) -> None:
    for i, qid in enumerate(qids):
        q = qone("SELECT * FROM questions WHERE id=?", (qid,))
        if q is None: continue
        opts = jload(q["options"], [])
        chosen = answers.get(qid, -1)
        ok = chosen == q["correct"]
        mark = "✅" if ok else "❌"
        st.markdown(f"**{mark} Item {i+1} · {TOPIC_BY_ID[q['topic_id']]['name']}** — {q['stem']}")
        st.markdown(f"Your answer: **{chr(65+chosen) if chosen >= 0 else '—'}** · Correct: "
                    f"**{chr(65+q['correct'])} · {opts[q['correct']]}**")
        st.caption(q["explanation"])
        evidence_panel(jload(q["evidence"], []), [], query=q["stem"])
        st.divider()

def render_result(res: dict[str, Any], qids: list[str], answers: dict[str, int], compact: bool = False) -> None:
    passed = res["passed"]; score = res["score"]
    banner("ok" if passed else "bad",
           f"<div><b>{'PASSED' if passed else 'NOT PASSED'}</b> — {score}% "
           f"({res.get('correct', '—')}/{res.get('n', len(qids))} correct · pass mark {PASS_MARK:.0f}%) · "
           f"attempt {esc(res['exam_id'])}<br><span style='color:#F5D48F'>Practice result — not an officially "
           f"recognized qualification.</span></div>")
    if not compact:
        c1, c2 = st.columns([1, 1.4])
        with c1:
            fig = go.Figure(go.Indicator(mode="gauge+number", value=score,
                                         number=dict(suffix="%", font=dict(color=GOLD if passed else RED, size=42)),
                                         gauge=dict(axis=dict(range=[0, 100], tickfont=dict(color=MUTED)),
                                                    bar=dict(color=GOLD if passed else RED), bgcolor=PANEL,
                                                    bordercolor=LINE,
                                                    threshold=dict(line=dict(color=VIOLET, width=3), value=PASS_MARK))))
            fig_base(fig, 230); w_plotly(fig, key="res_gauge")
        with c2:
            per = res.get("per_topic")
            if per:
                st.markdown(html_table(["Topic", "Correct", "Items", "Rate"],
                                       [[esc(TOPIC_BY_ID[t]["name"]), str(v[0]), str(v[1]), f"{100*v[0]/v[1]:.0f}%"]
                                        for t, v in per.items()], max_h=230), unsafe_allow_html=True)
        cred = res.get("cred")
        if passed and cred:
            name = learner_name(cred["learner_id"])
            st.markdown(make_cert_html(cred, name), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                w_download("⬇ Certificate (HTML, self-contained)", make_cert_html(cred, name, standalone=True),
                           f"{cred['id']}_certificate.html", "text/html", key="res_cert_dl")
            with c2:
                payload = dict(exam=res["exam_id"], learner=name, score=score, passed=passed,
                               credential=cred["id"], verify=cred["verify"], issued=cred["issued"],
                               disclaimer="Practice credential — not an officially recognized banking qualification.")
                w_download("⬇ Result JSON", json.dumps(payload, indent=2), f"{res['exam_id']}_result.json",
                           "application/json", key="res_json_dl")
        elif not passed:
            banner("info", "No credential issued. Review the debrief below and keep practicing — the gate will still be there.")
        with st.expander("📖 Post-exam debrief — cited explanations"):
            debrief(qids, answers)
    else:
        st.markdown("**📖 Post-exam debrief — cited explanations**")
        debrief(qids, answers)

def page_cert() -> None:
    section_title("Certification administration · practice track", "Certification Desk",
                  f"Timed {EXAM_MINUTES}-minute blueprint exam · pass mark {PASS_MARK:.0f}% · no explanations during the exam.")
    ss = st.session_state
    lid = ss.active_learner
    banner("cert", "🎓 <div><b>Recognition scope.</b> This desk issues a <b>platform practice credential</b> on synthetic "
                   "content. It is not an officially recognized banking qualification, licence or regulatory certification. "
                   "Practice scores and this credential must never be presented as one.</div>")
    if ss.get("exam_force_submit") and ss.get("exam") and not ss["exam"].get("submitted"):
        finalize_exam(auto=True)
    if ss.get("exam") is None:
        row = qone("SELECT * FROM exams WHERE learner_id=? AND status='in_progress' ORDER BY started DESC", (lid,))
        if row:
            started = parse_iso(row["started"]).timestamp()
            ss.exam = dict(id=row["id"], learner=lid, qids=jload(row["question_ids"], []),
                           answers={k: int(v) for k, v in jload(row["answers"], {}).items()},
                           flags=jload(row["flags"], []), idx=0, start=started, submitted=False)
            if time.time() > started + EXAM_MINUTES * 60:
                finalize_exam(auto=True)
            else:
                banner("info", "Resumed your active attempt — the timer never stopped.")
    exam = ss.get("exam")
    if exam and not exam.get("submitted"):
        exam_timer()
        qids = exam["qids"]; n = len(qids)
        answered = len(exam["answers"])
        st.caption(f"Attempt {exam['id']} · {answered}/{n} answered · answers autosave · unanswered items score as misses.")
        nav_cols = st.columns(6)
        for i in range(n):
            qid = qids[i]
            lbl = f"{i+1}" + (" ✓" if qid in exam["answers"] else "") + (" 🚩" if qid in exam["flags"] else "")
            with nav_cols[i % 6]:
                w_button(lbl, key=f"ex_nav_{i}", kind="primary" if i == exam["idx"] else "secondary",
                         on_click=lambda i=i: ss.exam.update(idx=i))
        idx = exam["idx"]; qid = qids[idx]
        q = qone("SELECT * FROM questions WHERE id=?", (qid,))
        opts = jload(q["options"], [])
        st.markdown(f'<div class="bk-card"><div>{topic_badge(q["topic_id"])} {diff_dots(q["difficulty"])} '
                    f'{badge(f"item {idx+1} of {n}", "violet")}</div>'
                    f'<div class="bk-stem">{esc(q["stem"])}</div></div>', unsafe_allow_html=True)
        def save_ans(qid=qid, key=f"ex_opt_{qid}") -> None:
            val = st.session_state.get(key)
            if val is not None:
                ss.exam["answers"][qid] = int(val)
                execute("UPDATE exams SET answers=? WHERE id=?", (jdump(ss.exam["answers"]), ss.exam["id"]))
        st.radio("Answer", list(range(4)), format_func=lambda i: f"{chr(65+i)} · {opts[i]}",
                 index=exam["answers"].get(qid), key=f"ex_opt_{qid}", on_change=save_ans,
                 label_visibility="collapsed")
        def flip_flag(qid=qid, key=f"ex_flag_{qid}") -> None:
            flags = set(ss.exam["flags"])
            flags.add(qid) if st.session_state.get(key) else flags.discard(qid)
            ss.exam["flags"] = sorted(flags)
            execute("UPDATE exams SET flags=? WHERE id=?", (jdump(ss.exam["flags"]), ss.exam["id"]))
        st.toggle("🚩 Flag for review", value=qid in exam["flags"], key=f"ex_flag_{qid}", on_change=flip_flag)
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1: w_button("← Previous", key="ex_prev", disabled=idx == 0,
                          on_click=lambda: ss.exam.update(idx=max(0, ss.exam["idx"] - 1)))
        with c2: w_button("Next →", key="ex_next", disabled=idx == n - 1,
                          on_click=lambda: ss.exam.update(idx=min(n - 1, ss.exam["idx"] + 1)))
        if answered < n:
            banner("warn", f"{n - answered} item(s) unanswered — they will be scored as misses on submit or timeout.")
        if w_button(f"📮 Submit exam ({answered}/{n} answered)", key="ex_submit", kind="primary"):
            finalize_exam(auto=False); st.rerun()
        with st.expander("Abandon attempt"):
            conf = st.checkbox("I understand this attempt will be recorded as abandoned.", key="ex_ab_conf")
            if w_button("Abandon", key="ex_ab", disabled=not conf):
                execute("UPDATE exams SET status='abandoned', submitted=? WHERE id=?", (now_iso(), exam["id"]))
                log_event("exam", learner_name(lid), f"Abandoned attempt {exam['id']}.")
                ss.exam = None; st.toast("Attempt abandoned.", icon="🗑️"); st.rerun()
    else:
        if exam and exam.get("submitted"):
            render_result(exam["result"], exam["qids"], exam["answers"])
            if w_button("Start a new attempt", key="ex_new", kind="primary"):
                ss.exam = None; st.rerun()
        else:
            ok, r = eligible(lid)
            stt = learner_stats(lid); _, parts = readiness_of(stt)
            c1, c2 = st.columns([1, 1.3])
            with c1:
                fig = go.Figure(go.Indicator(mode="gauge+number", value=r,
                                             number=dict(suffix="%", font=dict(color=GOLD, size=40)),
                                             gauge=dict(axis=dict(range=[0, 100], tickfont=dict(color=MUTED)),
                                                        bar=dict(color=GOLD), bgcolor=PANEL,
                                                        bordercolor=LINE,
                                                        steps=[dict(range=[0, 70], color=PANEL2),
                                                               dict(range=[70, 100], color="#1B2A47")],
                                                        threshold=dict(line=dict(color=VIOLET, width=3), value=70))))
                fig_base(fig, 240); w_plotly(fig, key="cert_gauge")
                st.caption(f"Gate ≥ 70% · mastery {parts['mastery']:.0f}% · coverage {parts['coverage']:.0f}% · "
                           f"recent accuracy {parts['recent']:.0f}%")
                if lid in get_meta("elig_overrides", []):
                    banner("info", "Instructor override active for this learner (audited).")
                if not ok:
                    banner("warn", "Readiness below the gate — keep practicing, or ask an instructor for an audited override.")
                    w_button("🎯 Back to practice →", key="cert_pr", on_click=goto("Adaptive Practice"))
            with c2:
                st.markdown('<div class="bk-eyebrow">Exam blueprint & rules</div>', unsafe_allow_html=True)
                st.markdown(html_table(["Topic", "Items"],
                                       [[esc(TOPIC_BY_ID[t]["name"]), str(k)] for t, k in BLUEPRINT.items()],
                                       max_h=260), unsafe_allow_html=True)
                st.markdown(f"- {EXAM_MINUTES} minutes, auto-submit at timeout\n"
                            f"- Pass mark {PASS_MARK:.0f}% · single sitting · autosaved answers\n"
                            "- No explanations or source access during the exam\n"
                            "- Post-exam debrief with cited explanations\n"
                            "- Proctoring checklist is synthetic in this demo")
                honor = st.checkbox("I confirm this is my own work and I understand this is a practice credential, "
                                    "not an officially recognized qualification.", key="cert_honor")
                if w_button("🎓 Begin certification exam", key="cert_start", kind="primary",
                            disabled=not (ok and honor)):
                    qids = sample_blueprint(LIVE_RNG)
                    if len(qids) < 5:
                        banner("bad", "Not enough approved questions — generate and approve more first.")
                    else:
                        eid = uid("EX"); started = now_iso()
                        execute("INSERT INTO exams VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                (eid, lid, started, "", jdump(qids), "{}", "[]", None, None,
                                 "in_progress", 0, 0))
                        ss.exam = dict(id=eid, learner=lid, qids=qids, answers={}, flags=[], idx=0,
                                       start=parse_iso(started).timestamp(), submitted=False)
                        log_event("exam", learner_name(lid), f"Started certification attempt {eid} ({len(qids)} items).")
                        st.toast("🎓 Exam started — good luck!", icon="🎓"); st.rerun()
            last = qone("SELECT * FROM exams WHERE learner_id=? AND status='submitted' ORDER BY submitted DESC", (lid,))
            if last:
                with st.expander("📋 Last submitted attempt"):
                    render_result(dict(exam_id=last["id"], score=last["score"], passed=bool(last["passed"]),
                                       correct=round(last["score"] * len(jload(last["question_ids"], [])) / 100),
                                       n=len(jload(last["question_ids"], [])),
                                       per_topic=None, cred=qone("SELECT * FROM credentials WHERE exam_id=?", (last["id"],)),
                                       submitted=last["submitted"]),
                                  jload(last["question_ids"], []),
                                  {k: int(v) for k, v in jload(last["answers"], {}).items()}, compact=True)
    st.divider()
    st.markdown('<div class="bk-eyebrow">Credential registry & verification</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        code = st.text_input("Verify a credential code", key="cert_verify_in", placeholder="e.g. 1A2B3C4D5E6F")
        if w_button("🔍 Verify", key="cert_verify_btn"):
            cred = qone("SELECT * FROM credentials WHERE verify=?", (code.strip().upper(),))
            if cred is None:
                banner("bad", "No credential found for that code.")
            elif cred["status"] == "active":
                banner("ok", f"<div><b>Valid practice credential</b> — {esc(learner_name(cred['learner_id']))} · "
                             f"{cred['score']}% · issued {date_s(cred['issued'])} · {esc(cred['id'])}<br>"
                             f"<span style='color:#F5D48F'>Practice track only — not an officially recognized qualification.</span></div>")
            else:
                banner("bad", f"<div><b>Revoked</b> — {esc(cred['id'])} · reason: {esc(cred['note'])}</div>")
    with c2:
        stat = st.selectbox("Registry filter", ["all", "active", "revoked"], key="cert_reg_stat")
        creds = qrows("SELECT * FROM credentials ORDER BY issued DESC")
        if stat != "all": creds = [c for c in creds if c["status"] == stat]
        st.markdown(html_table(["Credential", "Learner", "Score", "Issued", "Status", "Verify"],
                               [[esc(c["id"]) + (" " + badge("simulated", "slate") if c["simulated"] else ""),
                                 esc(learner_name(c["learner_id"])), f'{c["score"]}%', date_s(c["issued"]),
                                 status_badge(c["status"]), f'<span style="font-family:monospace;color:#35C4C8">{c["verify"]}</span>']
                                for c in creds], max_h=240) if creds else '<div class="bk-empty">No credentials yet.</div>',
                    unsafe_allow_html=True)
    with st.expander("🛡️ Administrator — revocation & exports"):
        active = qrows("SELECT * FROM credentials WHERE status='active'")
        c1, c2, c3 = st.columns([2, 2, 1])
        target = c1.selectbox("Credential", [c["id"] for c in active] or ["—"],
                              format_func=lambda x: x if x == "—" else
                              f"{x} · {learner_name(next(c['learner_id'] for c in active if c['id']==x))}",
                              key="cert_rev_target")
        reason = c2.text_input("Reason", key="cert_rev_reason", placeholder="audited reason…")
        with c3:
            if w_button("Revoke", key="cert_rev_btn", disabled=target == "—"):
                execute("UPDATE credentials SET status='revoked', note=? WHERE id=?",
                        (reason.strip() or "Administrative revocation", target))
                log_event("revoke", INSTRUCTOR, f"Revoked {target}: {reason.strip() or 'administrative'}.")
                st.toast("Credential revoked.", icon="⚠️"); st.rerun()
        w_download("⬇ Registry CSV", pd.DataFrame(qrows("SELECT * FROM credentials")).to_csv(index=False).encode(),
                   "credential_registry.csv", "text/csv", key="cert_reg_csv")

# ----------------------------------------------------------------------------
# Sidebar, exports, reset
# ----------------------------------------------------------------------------
def snapshot_json() -> str:
    tables = ["documents", "chunks", "topics", "questions", "learners", "attempts", "events", "exams", "credentials", "meta"]
    return json.dumps(dict(exported_at=now_iso(), seed=RUN_SEED, db=DB_PATH.name,
                           disclaimer="Synthetic demo data. Practice scores are not officially recognized qualifications.",
                           tables={t: qrows(f"SELECT * FROM {t}") for t in tables}), indent=2, default=str)

def do_reset() -> None:
    if not st.session_state.get("confirm_reset"):
        st.toast("Tick the confirmation box first.", icon="⚠️"); return
    try:
        if DB_PATH.exists(): os.remove(DB_PATH)
    except OSError:
        st.toast("Could not remove DB file — close other sessions and retry.", icon="⚠️"); return
    st.cache_resource.clear()
    for k in list(st.session_state.keys()):
        del st.session_state[k]

def render_sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="bk-brand" style="font-size:21px">🏦 SmartBank <b>Academy</b></div>'
                    '<div class="bk-eyebrow" style="margin-top:10px">Navigate</div>', unsafe_allow_html=True)
        ss.nav_w = ss.page
        st.radio("Navigate", PAGES, format_func=lambda p: f"{PAGE_ICONS[p]}  {p}", key="nav_w",
                 label_visibility="collapsed",
                 on_change=lambda: setattr(ss, "page", ss.nav_w))
        st.divider()
        st.markdown('<div class="bk-eyebrow">Session</div>', unsafe_allow_html=True)
        exam_on = bool(ss.get("exam")) and not ss["exam"].get("submitted")
        learners = get_learners()
        ss.learner_w = ss.active_learner
        st.selectbox("Active learner", [L["id"] for L in learners], format_func=learner_name,
                     key="learner_w", disabled=exam_on,
                     on_change=lambda: (setattr(ss, "active_learner", ss.learner_w),
                                        ss.update(practice_q=None, practice_feedback=None)))
        if exam_on: st.caption("Learner locked while an exam is in progress.")
        ss.sim_w = ss.sim_running
        st.toggle("Live cohort simulation", key="sim_w",
                  on_change=lambda: (setattr(ss, "sim_running", ss.sim_w),
                                     log_event("system", "operator",
                                               f"Simulation {'resumed' if ss.sim_w else 'paused'} (sidebar).")))
        ss.speed_w = ss.sim_speed
        st.select_slider("Simulation speed", options=[0.5, 1.0, 2.0, 4.0], key="speed_w",
                         on_change=lambda: setattr(ss, "sim_speed", ss.speed_w))
        st.divider()
        st.markdown('<div class="bk-eyebrow">Data & safety</div>', unsafe_allow_html=True)
        w_download("⬇ Full snapshot JSON", snapshot_json(), "smartbank_snapshot.json",
                   "application/json", key="sb_snapshot")
        st.checkbox("I understand reset wipes the demo database", key="confirm_reset")
        w_button("♻️ Reset & reseed demo", key="sb_reset", on_click=do_reset)
        st.markdown('<div class="bk-card" style="padding:10px 12px;font-size:11.5px;color:#93A4BF">'
                    'Synthetic content · offline engine · no API keys.<br>'
                    '<b style="color:#F5D48F">Practice scores ≠ recognized qualifications.</b></div>',
                    unsafe_allow_html=True)
        st.caption(f"DB {DB_PATH.name} · seed {RUN_SEED}")

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def init_state() -> None:
    ss = st.session_state
    defaults = dict(page="Live Overview", active_learner="you", sim_running=True, sim_speed=1.0,
                    session_start=time.time(), practice_q=None, practice_feedback=None,
                    practice_topic="auto", exam=None, exam_force_submit=False,
                    factory_topic="aml", rv_limit=8)
    for k, v in defaults.items(): ss.setdefault(k, v)

def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    init_db()
    fresh = seed_if_empty()
    init_state()
    if fresh:
        st.toast("🏦 Demo data loaded — live cohort simulation running.", icon="🏦")
    render_sidebar()
    page_header()
    page = st.session_state.page
    {"Live Overview": page_overview, "Learning Library": page_library, "Topics & Coverage": page_topics,
     "Question Factory": page_factory, "Adaptive Practice": page_practice, "Progress & Analytics": page_progress,
     "Instructor Review": page_review, "Certification": page_cert}[page]()
    vec, _, rows, sig = get_index()
    up = int(time.time() - st.session_state.session_start)
    st.markdown(
        '<div style="margin-top:26px;text-align:center">'
        + f'<span class="bk-chip">🗄 {DB_PATH.name}</span><span class="bk-chip">🔏 corpus #{sig}</span>'
        + f'<span class="bk-chip">🧩 {len(rows)} chunks</span><span class="bk-chip">🌱 seed {RUN_SEED}</span>'
        + f'<span class="bk-chip">⏱ session {up//60:02d}:{up%60:02d}</span>'
        + '<span class="bk-chip">🔌 offline · no API keys · synthetic data</span>'
        + '<div style="font-size:11px;color:#7C8DA9;margin-top:8px">SmartBank Academy demo — practice scores and '
          'platform credentials are not officially recognized banking qualifications.</div></div>',
        unsafe_allow_html=True)

main()
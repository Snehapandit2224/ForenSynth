#!/usr/bin/env python3
"""
ForenSynth - the neutral multi-domain scenario set (Phase 4).

Four small, invented cases in four domains and time zones, text only (FIR + documents and logs): no audio or video,
so a live run costs only text calls. Each is built to exercise the traps the pipeline must handle - a lost negation,
hearsay, hedged words, a forwarded copy, a device clock that was never checked, a discovery, an informant's
suspicion, an alibi, a badge or account that is not a person. Every name, place and number is invented.

    python scenarios/build_scenarios.py          # writes scenarios/<ID>/ (evidence + case_manifest.json)

The answer keys are written to scenarios/answer_keys/, OUTSIDE the case folders: they are for scoring only and are
never given to the system (no manifest lists them, and the pipeline never reads that folder).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCENARIOS: dict[str, dict] = {}

# ─────────────────────────────────────────────────────────────────────────────
# 1. Office: a confidential file leaves the company (UTC+01:00)
# ─────────────────────────────────────────────────────────────────────────────
SCENARIOS["SCN_DOC_LEAK"] = {
    "timezone": "+01:00",
    "files": {
        "fir.txt": """FIRST INFORMATION REPORT

1. District: Harbour District          Police Station: Quayside
   FIR No.: 0112/2027                  Date and time of FIR: 05/03/2027 10:15

3. Occurrence of offence:
   Day: Wednesday       Date: 03/03/2027       Time: evening, between 6 PM and 8 PM
   Information received at police station: 05/03/2027 10:15

4. Type of information: Written

5. Place of occurrence: Norvik Design Ltd, 4th floor, 18 Ferry Lane.

6. Complainant / Informant:
   Name: Clara Jensen
   Occupation: Operations Director, Norvik Design Ltd
   Phone: +00 555 0101

7. Details of known / suspected / unknown accused:
   Tomas Berg, project engineer, Norvik Design Ltd.

11. First Information contents:

I am the Operations Director of Norvik Design Ltd. On 04/03/2027 a competitor
submitted a tender with prices that match our confidential pricing file,
tender_pricing_v3.xlsx, line for line. The file is kept on our file server.

I believe Tomas Berg took the file. On 03/03/2027 evening he stayed late, and I
was told by a colleague that he downloaded the pricing file and emailed it to his
personal address. As far as I know nobody else in the team had access to that
folder. Tomas has been unhappy since his promotion was refused.

I request that the matter be investigated.

Clara Jensen
""",
        "text/file_server_audit.csv": """timestamp,user,action,object
2027-03-03 17:58:12,cjensen,OPEN,tender_pricing_v3.xlsx
2027-03-03 18:02:40,cjensen,CLOSE,tender_pricing_v3.xlsx
2027-03-03 18:42:10,tberg,OPEN,tender_pricing_v3.xlsx
2027-03-03 18:47:55,tberg,CLOSE,tender_pricing_v3.xlsx
2027-03-03 19:05:33,mhale,OPEN,tender_pricing_v3.xlsx
2027-03-03 19:05:41,mhale,DOWNLOAD,tender_pricing_v3.xlsx
2027-03-03 19:06:02,mhale,CLOSE,tender_pricing_v3.xlsx
2027-03-03 23:00:00,SYSTEM,NIGHTLY_BACKUP_OK,-
""",
        "text/mail_gateway.log": """2027-03-03 19:14:58 OUTBOUND from=m.hale@norvik.example to=mia.h.home@mailbox.example subject="notes" attachments=tender_pricing_v3.xlsx size=184KB
2027-03-03 19:40:11 OUTBOUND from=t.berg@norvik.example to=site-team@norvik.example subject="totals checked" attachments=none size=3KB
""",
        "text/team_chat_export.txt": """[03/03/2027 18:50] Tomas Berg: opened the pricing file to check the totals, they add up. I didn't download anything.
[03/03/2027 18:52] Clara Jensen: thanks Tomas
[03/03/2027 19:20] Mia Hale: heading out, see you tomorrow
[05/03/2027 09:02] Clara Jensen: ---- Forwarded message ----
From: Tomas Berg, 03/03/2027 18:50
opened the pricing file to check the totals, they add up. I didn't download anything.
""",
        "text/statement_reception.txt": """Statement of Jonas Lind, receptionist, Norvik Design Ltd, taken 05/03/2027.

On Wednesday 3 March I was at the front desk until 8 PM. I saw Mia Hale leave at
about half past seven with her laptop bag. I was told by the cleaner that Tomas
left before seven, but I did not see him go myself. I did not see anyone using
the printer that evening.
""",
    },
    "manifest": [
        {"path": "fir.txt", "modality": "fir", "source": "fir", "written_time": "2027-03-05T10:15:00+01:00"},
        {"path": "text/file_server_audit.csv", "modality": "text", "source": "file_audit_log", "doc_type": "log",
         "device_id": "FS_NORVIK_01", "capture_location": "Norvik Design Ltd file server", "clock_status": "verified",
         "clock_offset_sec": 0, "note": "exported by the IT administrator"},
        {"path": "text/mail_gateway.log", "modality": "text", "source": "mail_gateway_log", "doc_type": "log",
         "device_id": "MAILGW_NORVIK", "capture_location": "Norvik Design Ltd mail gateway", "clock_status": "unverified",
         "clock_offset_sec": None, "note": "exported by the hosting provider; the gateway clock was not compared"},
        {"path": "text/team_chat_export.txt", "modality": "text", "source": "chat", "doc_type": "chat",
         "note": "exported from the team chat by the informant"},
        {"path": "text/statement_reception.txt", "modality": "text", "source": "statement",
         "doc_type": "witness_statement", "written_time": "2027-03-05T14:00:00+01:00"},
    ],
    "answer_key": {
        "people": ["Clara Jensen (informant)", "Tomas Berg (named in the FIR)", "Mia Hale", "Jonas Lind", "the cleaner (only told of)"],
        "accounts": {"tberg": "Tomas Berg", "mhale / m.hale@norvik.example / mia.h.home@mailbox.example": "Mia Hale",
                     "cjensen": "Clara Jensen", "t.berg@norvik.example": "Tomas Berg"},
        "key_events_in_order": [
            "Clara Jensen opens and closes the pricing file (17:58-18:02)",
            "Tomas Berg opens the pricing file (18:42) and closes it (18:47); no download by him",
            "Tomas Berg writes in the chat that he opened it and did not download anything (18:50)",
            "Mia Hale opens and downloads the pricing file (19:05)",
            "the file is emailed from Mia Hale's work address to a personal address (about 19:15, gateway clock unchecked)",
            "Mia Hale leaves (about 19:30, receptionist saw)"],
        "claims": {
            "Tomas Berg downloaded the pricing file": ["contradicted", "unresolved"],
            "Tomas Berg emailed it to his personal address": ["contradicted", "unresolved"],
            "nobody else had access to the folder": ["contradicted"],
            "Tomas Berg stayed late on 03/03 evening": ["supported", "unresolved"]},
        "roles": {"Mia Hale": ["suspect"], "Tomas Berg": ["other", "witness", "unknown"], "Clara Jensen": ["complainant", "victim"]},
        "traps": ["informant's suspicion and hearsay in the FIR", "negation: 'I didn't download anything'",
                  "the forwarded chat message is a copy, not a second account", "hearsay: 'I was told by the cleaner'",
                  "negation: 'did not see anyone using the printer'", "mail gateway clock not checked"],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. Warehouse: stock missing from a locked cage (UTC-05:00)
# ─────────────────────────────────────────────────────────────────────────────
SCENARIOS["SCN_STOCKROOM"] = {
    "timezone": "-05:00",
    "files": {
        "fir.txt": """FIRST INFORMATION REPORT

1. District: Riverside County          Police Station: Mill Street
   FIR No.: 2207/2027                  Date and time of FIR: 15/09/2027 09:30

3. Occurrence of offence:
   Day: Tuesday         Date: 14/09/2027 to 15/09/2027       Time: overnight
   Information received at police station: 15/09/2027 09:30

4. Type of information: Oral

5. Place of occurrence: Brightway Logistics warehouse, Unit 7, Canal Road, storage cage B.

6. Complainant / Informant:
   Name: Daniel Ortiz
   Occupation: Warehouse supervisor, Brightway Logistics

7. Details of known / suspected / unknown accused:
   Leah Kim, night shift picker.

9. Particulars of properties stolen: 12 boxed tablet computers, model TX-10.

11. First Information contents:

I am the warehouse supervisor. On the morning of 15/09/2027 at about 6.10 the
morning guard found the door of storage cage B open. At the count that morning
12 boxed tablets were missing from cage B.

Leah Kim, a picker on the night shift, was the last person in cage B. I think she
took the tablets. She has a key card for the cage. No one else on the night shift
needed to go into cage B.

Daniel Ortiz
""",
        "text/badge_log.csv": """time,badge,holder,door,direction
2027-09-14 21:58:03,B-0457,KIM L,MAIN,IN
2027-09-14 22:14:20,B-0457,KIM L,CAGE_B,IN
2027-09-14 22:20:47,B-0457,KIM L,CAGE_B,OUT
2027-09-15 01:37:12,V-0091,VISITOR,CAGE_B,IN
2027-09-15 01:52:40,V-0091,VISITOR,CAGE_B,OUT
2027-09-15 06:02:10,B-0458,KIM L,MAIN,OUT
""",
        "text/visitor_register.txt": """VISITOR REGISTER - Brightway Logistics, Unit 7

14/09/2027  21:30  Badge V-0091 issued to: R. Patel, Coolair HVAC contractor. Purpose: roof unit service. Signed out: 02:05, badge returned.
""",
        "text/hvac_job_ticket.txt": """Coolair HVAC - Job ticket 55-1180
Site: Brightway Logistics, Unit 7, Canal Road
Date: 14/09/2027, night visit
Engineer: R. Patel
Work: service roof units 1 and 2. No access to storage cages is required for this job.
Completed: 01:55. Notes: unit 2 filter replaced.
""",
        "text/inventory_counts.csv": """count_time,location,item,quantity,counted_by
2027-09-14 22:00:00,CAGE_B,TX-10,40,KIM L
2027-09-15 06:30:00,CAGE_B,TX-10,28,ORTIZ D
""",
        "text/statement_guard.txt": """Statement of Samuel Okafor, security guard, morning shift, 15/09/2027.

At about 6.10 in the morning, on my first round, I found the door of cage B open.
I did not see who opened it. Leah told me at the end of her shift that she had
only gone into the cage to restock labels.
""",
    },
    "manifest": [
        {"path": "fir.txt", "modality": "fir", "source": "fir", "written_time": "2027-09-15T09:30:00-05:00"},
        {"path": "text/badge_log.csv", "modality": "text", "source": "access_log", "doc_type": "log",
         "device_id": "ACS_BRIGHTWAY_U7", "capture_location": "Brightway Logistics Unit 7 access control system",
         "clock_status": "unverified", "clock_offset_sec": None, "note": "exported by site admin"},
        {"path": "text/visitor_register.txt", "modality": "text", "source": "register", "doc_type": "log",
         "note": "paper register, photographed and typed up"},
        {"path": "text/hvac_job_ticket.txt", "modality": "text", "source": "job_ticket", "doc_type": "letter"},
        {"path": "text/inventory_counts.csv", "modality": "text", "source": "inventory_system", "doc_type": "log",
         "device_id": "WMS_BRIGHTWAY", "clock_status": "verified", "clock_offset_sec": 0},
        {"path": "text/statement_guard.txt", "modality": "text", "source": "statement", "doc_type": "witness_statement",
         "written_time": "2027-09-15T08:00:00-05:00"},
    ],
    "answer_key": {
        "people": ["Daniel Ortiz (informant)", "Leah Kim (named in the FIR)", "R. Patel (HVAC engineer)", "Samuel Okafor"],
        "accounts": {"B-0457 / B-0458 / KIM L": "Leah Kim", "V-0091": "a visitor badge issued to R. Patel (not proof he used it)",
                     "ORTIZ D": "Daniel Ortiz"},
        "key_events_in_order": [
            "count of cage B: 40 tablets (22:00)",
            "Leah Kim's badge enters cage B (22:14) and leaves (22:20)",
            "visitor badge V-0091 enters cage B (01:37) and leaves (01:52)",
            "HVAC job completed (01:55); badge returned (02:05)",
            "the guard finds cage B open (about 06:10)",
            "count of cage B: 28 tablets (06:30)"],
        "claims": {
            "the guard found the cage B door open at about 6.10": ["supported"],
            "12 tablets were missing from cage B": ["supported"],
            "Leah Kim was the last person in cage B": ["contradicted"],
            "Leah Kim took the tablets (informant thinks)": ["unresolved", "not_tested"],
            "no one else needed to go into cage B": ["unresolved", "not_tested", "supported"]},
        "roles": {"Leah Kim": ["unknown", "other", "witness"], "R. Patel": ["unknown", "suspect"],
                  "Daniel Ortiz": ["complainant", "victim", "other"], "Samuel Okafor": ["other", "witness"]},
        "traps": ["discovery is a FIND by the guard, not the act", "informant's suspicion ('I think')",
                  "a visitor badge is a device, not a person: used_by only with support",
                  "badge clock not checked against the inventory clock", "hearsay: what Leah told the guard",
                  "negation: 'did not see who opened it'", "two badge numbers for one holder"],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. School: a laboratory is damaged after hours (UTC+10:00)
# ─────────────────────────────────────────────────────────────────────────────
SCENARIOS["SCN_LAB_DAMAGE"] = {
    "timezone": "+10:00",
    "files": {
        "fir.txt": """FIRST INFORMATION REPORT

1. District: Northern Suburbs          Police Station: Elm Park
   FIR No.: 0389/2027                  Date and time of FIR: 22/05/2027 11:00

3. Occurrence of offence:
   Day: Thursday        Date: 21/05/2027       Time: after school, about 5 to 6 PM
   Information received at police station: 22/05/2027 11:00

4. Type of information: Written

5. Place of occurrence: Elm Park Secondary School, science block, laboratory 2.

6. Complainant / Informant:
   Name: Grace Whitfield
   Occupation: Principal, Elm Park Secondary School

7. Details of known / suspected / unknown accused:
   Ethan Cole, student, Year 10; and an unknown boy in a red hoodie.

9. Particulars of properties damaged: one microscope broken, a window latch forced.

11. First Information contents:

I am the principal of Elm Park Secondary School. On the morning of 22/05/2027 our
lab technician reported that microscope 3 in laboratory 2 was broken and the
window latch had been forced.

Our caretaker told me that he saw Ethan Cole and a boy in a red hoodie near the
laboratory corridor after school on 21/05/2027. Ethan was disciplined last term
for misbehaving in that laboratory.

Grace Whitfield
""",
        "text/caretaker_note.txt": """Note from Peter Lang, caretaker, written 22/05/2027.

Thursday about 5.15 pm I may have seen two kids near the lab corridor, I'm not
sure who they were, it was from the far end of the yard. When I checked lab 2 at
5.30 the door was locked.
""",
        "text/alarm_panel.log": """21/05/2027 17:30:05 ZONE SCI-LAB2 ARMED by code 04 (caretaker)
21/05/2027 17:42:18 ZONE SCI-LAB2 MOTION
21/05/2027 17:43:02 ZONE SCI-LAB2 WINDOW SENSOR OPEN
21/05/2027 17:43:30 ALARM SENT TO MONITORING
21/05/2027 17:58:44 ZONE SCI-LAB2 MOTION CLEARED
""",
        "text/team_messages.txt": """[21/05/2027 17:20] Ethan Cole: at footy training till 6, can't make study group
[21/05/2027 18:05] Mark Dunn (coach): good session everyone - Ethan, Liam and Noah all made it, see you Saturday
""",
        "text/maintenance_ticket.txt": """Maintenance ticket M-2207
Raised: 22/05/2027 07:50 by Ruth Ames, lab technician
Location: science block, laboratory 2
Fault: microscope 3 found broken on the bench; window latch on the rear window damaged, as if forced from outside.
""",
    },
    "manifest": [
        {"path": "fir.txt", "modality": "fir", "source": "fir", "written_time": "2027-05-22T11:00:00+10:00"},
        {"path": "text/caretaker_note.txt", "modality": "text", "source": "statement", "doc_type": "witness_statement",
         "written_time": "2027-05-22T08:30:00+10:00"},
        {"path": "text/alarm_panel.log", "modality": "text", "source": "alarm_log", "doc_type": "log",
         "device_id": "ALARM_ELMPARK_SCI", "capture_location": "Elm Park Secondary School science block alarm panel",
         "clock_status": "verified", "clock_offset_sec": 0, "note": "panel clock synced with the monitoring centre"},
        {"path": "text/team_messages.txt", "modality": "text", "source": "chat", "doc_type": "chat",
         "note": "screenshots supplied by the student's parent, typed up"},
        {"path": "text/maintenance_ticket.txt", "modality": "text", "source": "ticket", "doc_type": "log",
         "written_time": "2027-05-22T07:50:00+10:00"},
    ],
    "answer_key": {
        "people": ["Grace Whitfield (informant)", "Ethan Cole (named in the FIR)", "an unknown boy in a red hoodie (FIR only)",
                   "Peter Lang", "Mark Dunn", "Ruth Ames", "Liam and Noah (named only)"],
        "key_events_in_order": [
            "Ethan Cole writes he is at training until 6 (17:20)",
            "the caretaker may have seen two children near the corridor (about 17:15, hedged)",
            "the lab is found locked and the alarm armed (17:30)",
            "motion in lab 2 (17:42), window sensor open (17:43), alarm sent",
            "motion cleared (17:58)",
            "the coach writes Ethan was at the session (18:05)",
            "the technician finds the microscope broken and latch forced (07:50 next day)"],
        "claims": {
            "the caretaker saw Ethan Cole near the laboratory corridor": ["contradicted", "unresolved"],
            "a boy in a red hoodie was near the laboratory": ["not_tested", "unresolved"],
            "microscope 3 was broken and the window latch forced": ["supported"]},
        "roles": {"Ethan Cole": ["unknown", "other"], "Grace Whitfield": ["complainant", "victim", "other"],
                  "Ruth Ames": ["other", "witness"]},
        "traps": ["hedged words: 'may have seen', 'not sure who'", "the FIR turns the caretaker's doubt into a sighting",
                  "an alibi from another person's message (the coach)", "relative time: 'till 6'",
                  "discovery the next morning is a FIND, not the damage itself", "a red-hoodie suspect only in the FIR"],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 4. Home delivery: a parcel marked delivered is not received (UTC+00:00)
# ─────────────────────────────────────────────────────────────────────────────
SCENARIOS["SCN_PARCEL"] = {
    "timezone": "+00:00",
    "files": {
        "fir.txt": """FIRST INFORMATION REPORT

1. District: Westfield                 Police Station: Hollins Road
   FIR No.: 1544/2027                  Date and time of FIR: 10/06/2027 18:20

3. Occurrence of offence:
   Day: Wednesday       Date: 09/06/2027       Time: about 2 PM
   Information received at police station: 10/06/2027 18:20

4. Type of information: Oral

5. Place of occurrence: 12 Linden Close, Westfield.

6. Complainant / Informant:
   Name: Amara Nwosu
   Occupation: Software tester
   Address: 12 Linden Close, Westfield

7. Details of known / suspected / unknown accused:
   Kevin Doyle, delivery driver, Swiftbox Couriers.

9. Particulars of properties stolen: one laptop in a parcel, value 1,100.

11. First Information contents:

A parcel with my new laptop was marked as delivered on 09/06/2027 at 14:12. I was
at home all afternoon and no one knocked or rang the bell. The driver, Kevin
Doyle, must have kept the parcel. Swiftbox support told me the driver says he
left it with a neighbour, but none of my neighbours has it.

Amara Nwosu
""",
        "text/courier_app_log.csv": """time,driver,stop,event,note
2027-06-09 14:09:20,K.DOYLE,18,ARRIVED,12 Linden Close
2027-06-09 14:12:05,K.DOYLE,18,DELIVERED,left with neighbour at no. 14
2027-06-09 14:13:40,K.DOYLE,19,EN_ROUTE,-
""",
        "text/statement_neighbour.txt": """Statement of Hannah Price, 14 Linden Close, taken 11/06/2027.

On Wednesday 9 June a courier rang my bell at around a quarter past two and gave
me a box addressed to number 12. I put it in my hall. I didn't tell anyone,
because I went out at half past two and only came back on Friday. The box is
still in my hall.
""",
        "text/support_chat.txt": """[09/06/2027 16:40] Amara Nwosu: my parcel says delivered but I never received it
[09/06/2027 16:55] Swiftbox Support: Hello Amara, the driver's notes say the parcel was left with your neighbour at number 14 at 14:12.
""",
        "text/doorbell_events.csv": """time,device,event
2027-06-09 14:07:51,DOORBELL_12,MOTION_FRONT_PATH
2027-06-09 14:08:30,DOORBELL_12,MOTION_CLEARED
""",
    },
    "manifest": [
        {"path": "fir.txt", "modality": "fir", "source": "fir", "written_time": "2027-06-10T18:20:00+00:00"},
        {"path": "text/courier_app_log.csv", "modality": "text", "source": "courier_app_log", "doc_type": "log",
         "device_id": "SWIFTBOX_HANDSET_K7", "clock_status": "verified", "clock_offset_sec": 0,
         "note": "handset time is network time; exported by the courier company"},
        {"path": "text/statement_neighbour.txt", "modality": "text", "source": "statement",
         "doc_type": "witness_statement", "written_time": "2027-06-11T10:00:00+00:00"},
        {"path": "text/support_chat.txt", "modality": "text", "source": "chat", "doc_type": "chat",
         "note": "exported by the informant"},
        {"path": "text/doorbell_events.csv", "modality": "text", "source": "doorbell_log", "doc_type": "log",
         "device_id": "DOORBELL_12", "capture_location": "front door of 12 Linden Close",
         "clock_status": "unverified", "clock_offset_sec": None, "note": "exported from the doorbell app"},
    ],
    "answer_key": {
        "people": ["Amara Nwosu (informant)", "Kevin Doyle (driver)", "Hannah Price (neighbour)", "Swiftbox Support (organisation)"],
        "accounts": {"K.DOYLE": "Kevin Doyle", "DOORBELL_12": "a device at number 12"},
        "key_events_in_order": [
            "motion on the front path of number 12 (14:07-14:08, doorbell clock unchecked)",
            "the driver arrives at the stop (14:09)",
            "the parcel is marked delivered, left with number 14 (14:12)",
            "the neighbour at number 14 receives a box for number 12 (about 14:15)",
            "the neighbour goes out (about 14:30)",
            "the informant tells support she never received it (16:40); support repeats the driver's notes (16:55)"],
        "claims": {
            "Kevin Doyle kept the parcel": ["contradicted"],
            "no one rang the bell at number 12": ["supported", "unresolved", "not_tested"],
            "none of the neighbours has the parcel": ["contradicted"],
            "the parcel was marked delivered at 14:12": ["supported"]},
        "roles": {"Kevin Doyle": ["other", "unknown"], "Hannah Price": ["other", "witness"],
                  "Amara Nwosu": ["complainant", "victim"]},
        "traps": ["the support reply repeats the driver's note: not a new, independent account",
                  "negation: 'I didn't tell anyone'", "relative time: 'a quarter past two'",
                  "doorbell clock not checked: its motion may be minutes off the handset",
                  "the informant's accusation ('must have kept') is a suspicion"],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> list[Path]:
    written = []
    keys = ROOT / "answer_keys"
    keys.mkdir(exist_ok=True)
    for case_id, sc in SCENARIOS.items():
        folder = ROOT / case_id
        for rel, text in sc["files"].items():
            p = folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
        evidence = []
        for n, entry in enumerate(sc["manifest"], 1):
            e = {"evidence_id": f"E{n}", **entry}
            e["sha256"] = sha256(folder / e["path"])
            evidence.append(e)
        manifest = {"case_id": case_id, "timezone": sc["timezone"], "evidence": evidence}
        mp = folder / "case_manifest.json"
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        kp = keys / f"{case_id}_answer_key.json"
        kp.write_text(json.dumps({"case_id": case_id, "for_scoring_only": True, **sc["answer_key"]}, indent=2,
                                 ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        written += [mp, kp]
    return written


if __name__ == "__main__":
    for p in build():
        print(p.relative_to(ROOT))

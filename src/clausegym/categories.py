"""
The CUAD clause categories that ClauseGym scores.
CUAD = Contract Understanding Atticus Dataset.
The values are CUAD's own labels.
"""

from enum import Enum


class Category(str, Enum):
    GOVERNING_LAW = "Governing Law"
    ANTI_ASSIGNMENT = "Anti-Assignment"
    CAP_ON_LIABILITY = "Cap On Liability"
    AUDIT_RIGHTS = "Audit Rights"
    TERMINATION_FOR_CONVENIENCE = "Termination For Convenience"
    INSURANCE = "Insurance"
    IP_OWNERSHIP_ASSIGNMENT = "Ip Ownership Assignment"
    CHANGE_OF_CONTROL = "Change Of Control"
    NON_COMPETE = "Non-Compete"
    RENEWAL_NOTICE_PERIOD = "Notice Period To Terminate Renewal"


DESCRIPTIONS: dict[Category, str] = {
    Category.GOVERNING_LAW: "Which jurisdiction's law governs the contract.",
    Category.ANTI_ASSIGNMENT: "Consent is needed to assign the contract or its rights.",
    Category.CAP_ON_LIABILITY: "Limits the amount a party can owe in damages.",
    Category.AUDIT_RIGHTS: "A party may inspect or audit the other's books or records.",
    Category.TERMINATION_FOR_CONVENIENCE: "A party may end the contract without cause.",
    Category.INSURANCE: "A party must carry insurance coverage.",
    Category.IP_OWNERSHIP_ASSIGNMENT: "Intellectual property created is assigned to one party.",
    Category.CHANGE_OF_CONTROL: "Rights change if a party is acquired or merges.",
    Category.NON_COMPETE: "A party is restricted from competing with the other.",
    Category.RENEWAL_NOTICE_PERIOD: "Notice needed to stop the contract from renewing.",
}

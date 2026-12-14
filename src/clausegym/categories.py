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

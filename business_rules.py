BUSINESS_RULES = {

    "avg_nsd": {

        "display_name":
        "Non-Skid Depth",

        "thresholds": [

            {
                "condition":
                ">=15",

                "status":
                "Healthy",

                "risk":
                "Low",

                "action":
                "Routine monitoring"
            },

            {
                "condition":
                ">=8",

                "status":
                "Moderate Wear",

                "risk":
                "Medium",

                "action":
                "Schedule inspection"
            },

            {
                "condition":
                "<8",

                "status":
                "High Risk",

                "risk":
                "High",

                "action":
                "Immediate inspection"
            },

            {
                "condition":
                "<=3",

                "status":
                "Critical",

                "risk":
                "Critical",

                "action":
                "Replacement recommended"
            }
        ]
    }
}


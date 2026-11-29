# Required inputs
income = float(input("Enter monthly income: "))
debt = float(input("Enter monthly debt: "))

# Formula: FHI = (Monthly Debt / Monthly Income) * 100
fhi = (debt / income) * 100

# Logic criteria for status
if fhi <= 20:
    status = "EXCELLENT"
elif fhi <= 40:
    status = "STABLE"
elif fhi <= 60:
    status = "RISKY"
else:
    status = "CRITICAL"

# Final output
print(f"Your FHI is {fhi}% and your status is: {status}.")
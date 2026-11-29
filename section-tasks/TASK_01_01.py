# Inputs for name, department, and experience
name = input("Enter your name: ")
department = input("Enter your department: ")
experience = int(input("Enter your years of experience: ")) # Convert input to integer

# Logic criteria to determine bonus
if experience >= 10:
    bonus = "25%"
elif experience >= 5:
    bonus = "15%"
elif experience >= 2:
    bonus = "10%"
else:
    bonus = "5%"

# Final output message
print(f"Hello {name}, for your work in {department}, your bonus rate is {bonus}.")
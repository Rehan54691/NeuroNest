from ai_agent import find_nearby_therapists_by_location

loc = input("Enter location: ")
print(find_nearby_therapists_by_location.invoke({"location": loc}))
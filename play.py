from drone import Drone

drone = Drone()
for i in range(20):
    drone.step([0, 0.4, 0, 0])      # ask for 2.4 rad/s of roll
    print(i, "roll rate:", round(drone.rates[0], 2), " position:", drone.position.round(3))
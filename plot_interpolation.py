import numpy as np
import matplotlib.pyplot as plt
import os


def main():
    print("=== Plot Interpolation (from saved results) ===")

    # ==============================
    # User input
    # ==============================
    file_path = input("Enter path to saved .npz file: ")

    if not os.path.exists(file_path):
        print("File not found.")
        return

    # ==============================
    # Load saved interpolation
    # ==============================
    data = np.load(file_path, allow_pickle=True)

    t = data["t"]
    y = data["y"]
    t_fit = data["t_fit"]
    y_fit = data["y_fit"]
    var_names = data["var_names"]

    # method/param may be saved as numpy objects
    method = str(data["method"])
    param = data["param"].item() if data["param"].size == 1 else data["param"]
    
    

    num_component = y.shape[1]

    print(f"\nMethod: {method}")
    if param is not None:
        print(f"Parameter: {param}")

    # ==============================
    # Plot each component
    # ==============================
    for i in range(num_component):
        plt.figure(figsize=(7, 4))

        # Original data
        plt.plot(t, y[:, i], 'o-', label="Original", alpha=0.7)

        # Interpolated data
        plt.plot(t_fit, y_fit[:, i], '-', label="Interpolated")

        plt.title(f"{var_names[i]} ({method})")
        plt.xlabel("t")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()
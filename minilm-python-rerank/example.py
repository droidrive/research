import torch

from rerank import rank


def main():
    torch.set_num_threads(1)
    descriptions = [
        "Turn on the moonbase greenhouse lamps for the next growing cycle.",
        "Reserve a docking port for an arriving cargo shuttle.",
        "Send the weekly rover maintenance report to the ground crew.",
        "List the measured ice samples stored in the lab freezer.",
    ]
    scores, order = rank("reserve_shuttle_dock", descriptions)
    for index in order:
        print(round(scores[index], 3), descriptions[index])


if __name__ == "__main__":
    main()

"""DPO command alias; choose the training and study configs explicitly."""

if __package__:
    from .train_preference import main
else:
    from train_preference import main

if __name__ == "__main__":
    main()

import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")

    args = parser.parse_args()

    if args.prepare:
        prepare_data()
        print("Data prepared.")

    if args.train or args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        preds = predict(x_test)
        print("First 10 predictions:", preds[:10])

    if args.load:
        load_model()


if __name__ == "__main__":
    main()

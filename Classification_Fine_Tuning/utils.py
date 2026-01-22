import pandas as pd
import torch

def balance_dataset(df, label_col_name):
    label_to_count_dict = df[label_col_name].value_counts().sort_values(ascending = False).to_dict()
    label_with_min_count = min(label_to_count_dict, key=lambda x: label_to_count_dict[x])
    min_count = label_to_count_dict[label_with_min_count]

    df_lst = [
        df[df[label_col_name] == label_with_min_count]
        ]
    for label in df[label_col_name].unique():
        if label != label_with_min_count:
            df_lst.append(df[df[label_col_name] == label].sample(min_count, random_state=123))

    balanced_df = pd.concat(df_lst)
    return balanced_df

def train_valid_test_split(df, train_frac, validation_frac, test_frac):
    if train_frac + validation_frac + test_frac != 1:
        raise ValueError(f"train_frac, validation_frac and test_frac do not add up to 1!")
    
    # Shuffle the entire DataFrame
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    df_size = len(df)
    train_end = int(df_size * train_frac)
    validation_end = train_end + int(df_size * validation_frac)

    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df

def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]  # Logits of last output token
            predicted_labels = (torch.sigmoid(logits) > 0.5).long()

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels.flatten() == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


def calculate_loss_batch(input_batch, target_batch, model, device):
    criterion = torch.nn.BCEWithLogitsLoss()
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # Logits of last output token
    loss = criterion(logits.flatten(), target_batch.float())
    return loss

def calculate_loss_loader(data_loader, model, device, num_batches):
    # Having a parameter num_batches to control the number of batches to use
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calculate_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss/num_batches

def evaluate_model(model, train_loader, valid_loader, device, eval_iter):
    model.eval() # Switch off dropout and batch norm training behaviour
    with torch.no_grad(): # Turn off gradient tracking
        train_loss = calculate_loss_loader(train_loader, model, device, num_batches=eval_iter)
        valid_loss = calculate_loss_loader(valid_loader, model, device, num_batches=eval_iter)
    model.train() # Switch on dropout and batch norm training behaviour
    return train_loss, valid_loss

def train_classifier(
        model, train_loader, valid_loader,
        optimizer, device, num_epochs,
        eval_iter
        ):
    # Initialize lists to track losses and examples seen
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    examples_seen_lst = []

    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        for batch_ind, (input_batch, target_batch) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = calculate_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            # Optional evaluation step
            if batch_ind == len(train_loader)-1:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, valid_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                examples_seen_lst.append(examples_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Calculate accuracy after each epoch
        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(valid_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen_lst


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    model.eval()

    # Prepare inputs to the model
    input_ids = tokenizer.encode(text)
    supported_context_length = model.positional_embedding.weight.shape[0]
    # Note: In the book, this was originally written as pos_emb.weight.shape[1] by mistake
    # It didn't break the code but would have caused unnecessary truncation (to 768 instead of 1024)

    # Truncate sequences if they too long
    input_ids = input_ids[:min(max_length, supported_context_length)]
    assert max_length is not None, (
        "max_length must be specified. If you want to use the full model context, "
        "pass max_length=model.pos_emb.weight.shape[0]."
    )
    assert max_length <= supported_context_length, (
        f"max_length ({max_length}) exceeds model's supported context length ({supported_context_length})."
    )    
    # Alternatively, a more robust version is the following one, which handles the max_length=None case better
    # max_len = min(max_length,supported_context_length) if max_length else supported_context_length
    # input_ids = input_ids[:max_len]
    
    # Pad sequences to the longest sequence
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0) # add batch dimension

    # Model inference
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]  # Logits of the last output token
    prob = torch.sigmoid(logits)
    predicted_label = (prob > 0.5).flatten().long().item()

    # Return the classified result
    return prob, "spam" if predicted_label == 1 else "not spam"
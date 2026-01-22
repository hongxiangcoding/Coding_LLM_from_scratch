import torch

def calculate_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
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

def text_to_token_ids(text, tokenizer):
    encoded_tensor = tokenizer.encode(text, allowed_special = {'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded_tensor).unsqueeze(0) # Add a batch dimension as the first dim
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())

def generate_text(model, idx, max_new_tokens, context_size, temperature=1.0, top_k=None, eos_id=None):
    # idx has the shape (batch_size, n_token_before_context_length_cap)
    model.eval()
    eps = 1e-8
    batch_size = idx.shape[0]
    for _ in range(max_new_tokens):
        incomplete_batch = idx[:, -1] != eos_id
        batch_data = idx[incomplete_batch,:]

        if batch_data.shape[0] == 0:
            break

        idx_cond = batch_data[:, -context_size:] # Take the last N (context_size) tokens
        
        with torch.no_grad():
            logits = model(idx_cond) # logits has the shape (incomplete_batch_size, n_token, vocab_size)
        
        logits = logits[:, -1, :] # From (incomplete_batch_size, n_token, vocab_size) to (incomplete_batch_size, vocab_size)

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k, dim=-1)
            min_val = top_logits[:,-1].unsqueeze(1)
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        if temperature != 1:
            logits = logits/(temperature + eps)
        logits = torch.softmax(logits, dim=-1)
        idx_next = torch.multinomial(logits, 1)

        if idx_next == eos_id:  # Stop generating early if end-of-sequence token is encountered and eos_id is specified
            break        

        idx_next = torch.argmax(logits, dim=-1) # Output is (incomplete_batch_size, 1)

        padded_token = torch.tensor([eos_id] * batch_size).view(-1, 1)

        idx = torch.cat((idx, padded_token), dim=1) # Output is (incomplete_batch_size, n_token + 1)

        idx[incomplete_batch,-1] = idx_next

    model.train()

    return idx

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.context_length
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text(
            model=model, idx=encoded, max_new_tokens =30, context_size=context_size, eos_id=50256
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text)
    model.train()

def train_model(
        model, train_loader, valid_loader,
        optimizer, device, num_epochs,
        eval_iter, start_context, tokenizer
        ):
    train_losses, valid_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for batch_ind, (input_batch, target_batch) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = calculate_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if batch_ind == len(train_loader)-1: # True when it's the last batch
                train_loss, valid_loss = evaluate_model(
                    model, train_loader, valid_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                valid_losses.append(valid_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06}) "
                      f"Train loss {train_loss:.3f}, Val loss {valid_loss:.3f}")
                
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )
    return train_losses, valid_losses, track_tokens_seen
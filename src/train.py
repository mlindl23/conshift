"""Train the history correction with a frozen current-turn head."""

import argparse
from pathlib import Path

from .config import load_config
from .runtime import setup


def parse_arguments():
    """Read CLI options and resolve the training limits from configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', required=True)
    parser.add_argument('--validation-data', required=True)
    parser.add_argument(
        '--checkpoint', required=True,
        help='Frozen current-head state or ConShift initialization',
    )
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--config', help='YAML settings file')
    args = parser.parse_args()
    config = load_config(args.config)

    if args.max_epochs is None:
        args.max_epochs = config['max_epochs']
    if args.max_epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error('Limits must be positive')
    return args, config


def load_training_model(checkpoint_path, config):
    """Load a frozen head, optionally restoring a full ConShift checkpoint."""
    import torch
    from .model import ConShift

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state', checkpoint)
    head = {
        key: state.get('head.' + key, state.get(key))
        for key in ('weight', 'bias')
    }
    model = ConShift(head, config)
    if 'encoder.weight_ih_l0' in state:
        model.load_state_dict(state, strict=True)
    return model


def train_epoch(
    model, training_data, optimizer, parameters, sampler, pairs,
    config, epoch, steps, max_steps,
):
    """Train one epoch, stopping when the overall step limit is reached."""
    import torch
    from .dataset import inputs

    model.train()
    indices = torch.randperm(len(training_data['u']), generator=sampler)
    for batch_indices in indices.split(config['batch_size']):
        optimizer.zero_grad(set_to_none=True)
        loss = model.objective(
            inputs(training_data, batch_indices),
            training_data['labels'][batch_indices],
            pairs,
        )
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')

        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, config['gradient_clip'])
        optimizer.step()
        steps += 1
        print(
            f'epoch={epoch} step={steps} loss={float(loss.detach()):.6f}',
            flush=True,
        )
        if max_steps is not None and steps >= max_steps:
            break
    return steps


def validate(model, validation_data):
    """Rank checkpoints by average precision, then negative Brier score."""
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score
    from .dataset import inputs

    model.eval()
    with torch.no_grad():
        probability = model(*inputs(validation_data)).sigmoid().numpy()
    labels = validation_data['labels'].numpy()
    average_precision = float(average_precision_score(labels, probability))
    negative_brier = -float(np.mean((probability - labels) ** 2))
    return average_precision, negative_brier


def fit(model, training_data, validation_data, output, args, config):
    """Run training, checkpoint selection, and early stopping."""
    import torch

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(
        parameters,
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
    )
    sampler = torch.Generator().manual_seed(config['seed'])
    pairs = torch.Generator().manual_seed(config['seed'])
    best_metric = None
    reference_ap = None
    wait = 0
    steps = 0

    for epoch in range(1, args.max_epochs + 1):
        steps = train_epoch(
            model, training_data, optimizer, parameters, sampler, pairs,
            config, epoch, steps, args.max_steps,
        )
        metric = validate(model, validation_data)
        average_precision = metric[0]
        if best_metric is None or metric > best_metric:
            best_metric = metric
            torch.save(
                {
                    'state': model.state_dict(),
                    'epoch': epoch,
                    'validation_metric': metric,
                    'config': config,
                },
                output / 'best.pt',
            )

        if (
            reference_ap is None
            or average_precision - reference_ap >= config['min_delta']
        ):
            reference_ap = average_precision
            wait = 0
        else:
            wait += 1
        print(
            f"epoch={epoch} validation_AP={average_precision:.6f} "
            f"patience={wait}/{config['patience']}",
            flush=True,
        )
        if wait >= config['patience'] or (
            args.max_steps is not None and steps >= args.max_steps
        ):
            break


def main():
    args, config = parse_arguments()
    # Configure the runtime before importing numerical libraries.
    setup(config)
    import torch
    from .dataset import load_bundle

    print('START training (CPU, frozen current head)', flush=True)
    training_data = load_bundle(args.train_data, args.max_samples, config)
    validation_data = load_bundle(args.validation_data, args.max_samples, config)
    if len(torch.unique(validation_data['labels'])) != 2:
        raise ValueError('Validation needs both classes')

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    model = load_training_model(args.checkpoint, config)
    fit(model, training_data, validation_data, output, args, config)
    print('DONE ' + str(output / 'best.pt'), flush=True)


if __name__ == '__main__':
    main()

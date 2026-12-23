"""Evaluate cached features or compare ConShift ablation modes."""

import argparse
import csv
from pathlib import Path

from .config import load_config
from .runtime import setup


ABLATION_MODES = (
    'full',
    'without_history',
    'without_instruction_shift',
    'without_learned_projection',
)


def parse_arguments():
    parser = argparse.ArgumentParser(description='CPU cache-only inference')
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument(
        '--model',
        choices=['conshift', 'original_probe', 'text_only', 'constant_prior'],
        default='conshift',
    )
    parser.add_argument('--config', help='YAML settings file')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_samples is None:
        args.max_samples = config['evaluation_max_samples']
    return args, config


def load_evaluation_model(model_name, checkpoint_path, config):
    """Construct the selected model and restore its saved parameters."""
    import torch
    from .model import ConShift
    from .baselines import OriginalProbe, TextOnlyBaseline, ConstantPrior

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state', checkpoint)
    if model_name == 'conshift':
        head = {key: state['head.' + key] for key in ('weight', 'bias')}
        model = ConShift(head, config)
    elif model_name == 'original_probe':
        model = OriginalProbe(config['hidden_dimension'])
    elif model_name == 'text_only':
        model = TextOnlyBaseline(config['hidden_dimension'])
    else:
        model = ConstantPrior(checkpoint['training_prevalence'])

    if model_name != 'constant_prior':
        model.load_state_dict(state, strict=True)
    model.eval()
    return model


def predict_probability(model, model_name, data, mode):
    """Apply the input and output conventions of the selected model."""
    from .dataset import inputs

    if model_name == 'conshift':
        return model(*inputs(data), mode=mode).sigmoid()
    if model_name == 'constant_prior':
        return model(data['u'])
    if model_name == 'text_only':
        return model(data['u'], data['delta']).sigmoid()
    return model(data['u']).sigmoid()


def collect_predictions(model, model_name, data, ablation=False):
    import torch

    modes = ABLATION_MODES if ablation else ('full',)
    if ablation and model_name != 'conshift':
        raise ValueError('Ablations require ConShift')

    rows = []
    with torch.inference_mode():
        for mode in modes:
            probability = predict_probability(model, model_name, data, mode)
            for index, value in enumerate(probability):
                rows.append({
                    'index': index,
                    'mode': mode,
                    'probability': float(value),
                })
            print(f'INFERENCE {mode} samples={len(probability)}', flush=True)
    return rows


def save_predictions(output_path, rows):
    """Write a new CSV, refusing to overwrite an existing prediction file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['index', 'mode', 'probability'])
        writer.writeheader()
        writer.writerows(rows)
    return target


def main(ablation=False):
    args, config = parse_arguments()
    # Configure the runtime before importing numerical libraries.
    setup(config)
    from .dataset import load_bundle

    print('START loading cache and checkpoint', flush=True)
    data = load_bundle(args.data, args.max_samples, config)
    model = load_evaluation_model(args.model, args.checkpoint, config)
    rows = collect_predictions(model, args.model, data, ablation)
    target = save_predictions(args.output, rows)
    print('DONE ' + str(target), flush=True)


if __name__ == '__main__':
    main()

import json
import cv2
import numpy as np
import pytest
from sports_events.boxed_training import draw_boxes, RECIPE
from sports_events.frame_identity import video_frames
from sports_events.selector_vlm import input_parts
from sports_events.center20 import predict


def test_boxes_preserve_geometry_and_reject_mismatched_dimensions():
    image = np.zeros((60, 100, 3), np.uint8)
    record = {'width': 100, 'height': 60, 'objects': [
        {'bbox': [10, 20, 40, 50], 'kind': 'person', 'track_id': 'track_0001'}]}
    result = draw_boxes(image, record)
    assert result.shape == image.shape and np.any(result[20, 10])
    assert not image.any()
    assert np.array_equal(result[55:, 80:], image[55:, 80:])
    with pytest.raises(ValueError, match='dimensions'):
        draw_boxes(image, {**record, 'width': 101})


def test_box_prompt_does_not_expose_targets_or_assign_track_names():
    example = {'input_recipe': RECIPE, 'center_seconds': 1.0, 'players': [],
        'frames': [{'source_frame': i, 'timestamp': i/25, 'path': f'{i}.jpg'} for i in range(20)],
        'output': {'name': 'SECRET'}, 'original_annotation': 'FORBIDDEN'}
    text = json.dumps(input_parts(example, 'gs://example/boxed'))
    assert 'anonymous' in text and 'not player names' in text
    assert 'SECRET' not in text and 'FORBIDDEN' not in text
    assert text.count('fileData') == 20


def test_boxed_checkpoint_rejects_unboxed_inputs():
    with pytest.raises(ValueError, match='recipe'):
        predict(None, {'input_recipe': RECIPE}, None, {})


def test_verified_seek_matches_sequential_decode_and_rejects_wrong_reference(tmp_path):
    video = tmp_path/'test.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (100, 60))
    assert writer.isOpened()
    for i in range(8):
        image = np.full((60, 100, 3), i*25, np.uint8)
        writer.write(image)
    writer.release()
    sequential = list(video_frames(video, 3, 6))
    ref = tmp_path/'reference.jpg'
    cv2.imwrite(str(ref), sequential[0][1])
    fast = list(video_frames(video, 3, 6, verified_start_jpeg=ref))
    assert [m['source_frame'] for m, _ in fast] == [3, 4, 5]
    assert [m['decoded_sha256'] for m, _ in fast] == [m['decoded_sha256'] for m, _ in sequential]
    cv2.imwrite(str(ref), np.zeros((60, 100, 3), np.uint8))
    with pytest.raises(ValueError, match='trusted sequential'):
        list(video_frames(video, 3, 6, verified_start_jpeg=ref))


def test_export_audit_rejects_changed_original_timestamp(tmp_path):
    from sports_events.boxed_training import verify_export
    from sports_events.selector_vlm import render
    from sports_events.io import write_json
    from sports_events.vertex_dataset import sha
    dataset = tmp_path/'prepared'; clipdir = dataset/'clip'; clipdir.mkdir(parents=True)
    export = tmp_path/'export'; export.mkdir()
    image = np.zeros((60, 100, 3), np.uint8)
    cv2.imwrite(str(clipdir/'image.jpg'), image)
    cv2.imwrite(str(export/'image.jpg'), image)
    context = {'objects': [], 'camera_status': 'unknown', 'segment_id': None, 'track_scope': 'clip'}
    clipframes = [{'index': i, 'source_frame': i*3, 'broadcast_timestamp': i*.12,
                   'image': 'image.jpg', 'box_context': context} for i in range(20)]
    write_json(clipdir/'clip.json', {'id': 'clip', 'split': 'train', 'group_id': 'tenniset_V006', 'frames': clipframes})
    write_json(clipdir/'annotations.json', {'reviewed': True, 'events': []})
    frames = [{'source_frame': i*3, 'filtered_index_global': i, 'timestamp': i*.12,
               'path': 'image.jpg', 'box_context': context} for i in range(20)]
    example = {'id': 'example', 'video_id': 'V006', 'split': 'train', 'clip_id': 'clip',
        'input_recipe': RECIPE, 'center_seconds': 1, 'players': [], 'frames': frames,
        'target_id': 'target', 'output': {'name': 'unknown', 'action_base': 'hit', 'action_details': None, 'consequence': None}}
    write_json(export/'assets.json', {'image.jpg': sha(export/'image.jpg')})
    write_json(export/'examples.json', [example])
    render(export, 'gs://example/boxed')
    assert verify_export(export, dataset)['verified']
    example['frames'][10]['timestamp'] += 1
    write_json(export/'examples.json', [example])
    with pytest.raises(ValueError, match='context mismatch'):
        verify_export(export, dataset)

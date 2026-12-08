import { regionDisplayLabels } from '@/utils/infraUtils';

describe('regionDisplayLabels', () => {
  it('shows the display name in place of the context name', () => {
    expect(regionDisplayLabels('ctx-a', 'train', false)).toEqual({
      short: 'train',
      full: 'train, ctx-a',
    });
  });

  it('keeps the context name next to a display name it shares', () => {
    expect(regionDisplayLabels('ctx-b', 'shared', true)).toEqual({
      short: 'shared, ctx-b',
      full: 'shared, ctx-b',
    });
  });

  it('has nothing to add without a display name', () => {
    // None configured, or an API server that does not send the field.
    expect(regionDisplayLabels('ctx-a', undefined, undefined)).toBeNull();
    expect(regionDisplayLabels('ctx-a', null, false)).toBeNull();
    expect(regionDisplayLabels('', 'train', false)).toBeNull();
  });
});

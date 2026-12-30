// Material You Dark (ice-iris) + mirrored light scheme on top of MUI.
// All color roles, ambient surfaces, border hairlines, type scale and component styles live here.
import CheckRounded from '@mui/icons-material/CheckRounded';
import { createTheme } from '@mui/material/styles';

// Mirrored light ice-iris scheme (contrast >= 4.5:1 on text and primary buttons).
const light = {
  primary: '#B83B64', onPrimary: '#FFFFFF', primaryContainer: '#FCE2EA', onPrimaryContainer: '#691834',
  secondary: '#7C4899', onSecondary: '#FFFFFF', secondaryContainer: '#F0E5F7', onSecondaryContainer: '#432059',
  tertiary: '#9B5E3A', onTertiary: '#FFFFFF', tertiaryContainer: '#F9E6DA', onTertiaryContainer: '#562D16',
  info: '#3A64B0', onInfo: '#FFFFFF', infoContainer: '#E1EBFA', onInfoContainer: '#1E3A6E',
  error: '#B3261E', onError: '#FFFFFF', errorContainer: '#FADAD8', onErrorContainer: '#7B1A16',
  success: '#146C2E', successContainer: '#C8EDD3', onSuccessContainer: '#0E4E21',
  warning: '#825B00', warningContainer: '#FCE4B0', onWarningContainer: '#5A3E00',
  surface: '#F7F5FA', onSurface: '#1B1921', onSurfaceVariant: '#565463',
  surfaceContainerLowest: '#F0EDF4', surfaceContainerLow: '#F4F1F8', surfaceContainer: '#FFFFFF',
  surfaceContainerHigh: '#EFEBF4', surfaceContainerHighest: '#E6E1EE',
  outline: '#8B8798', outlineVariant: 'rgba(27, 25, 33, 0.12)',
  inverseSurface: '#26232D', inverseOnSurface: '#F5F2F8', inversePrimary: '#EE7798',
  heroBg: '#FFFFFF', heroAmbient: '#FBF1F5', heroAccent: '#B83B64', heroInk: '#FFFFFF',
  decodeBg: '#FFFFFF', decodeAmbient: '#F6EFFA', decodeAccent: '#7C4899', decodeInk: '#FFFFFF',
  prefillBg: '#FFFFFF', prefillAmbient: '#EEF3FB', prefillAccent: '#3A64B0', prefillInk: '#FFFFFF',
  neutralBg: '#FFFFFF', neutralAmbient: '#F8F6FB', neutralAccent: 'rgba(27, 25, 33, 0.18)',
  monolithHero: '#B83B64', monolithHeroInk: '#FFFFFF',
  monolithDecode: '#7C4899', monolithDecodeInk: '#FFFFFF',
  monolithPrefill: '#3A64B0', monolithPrefillInk: '#FFFFFF',
  monolithStopped: '#E6E1EE', monolithStoppedInk: '#3D3A47',
  monolithFailed: '#FADAD8', monolithFailedInk: '#7B1A16',
  chart1: '#7C4899', chart2: '#2563B8', chart3: '#B83B64', chart4: '#146C2E',
  chart5: '#A86400', chart6: '#0E7C7B', chart7: '#C2412D', chart8: '#4C51BF',
};

// Canonical Material You Dark + ice-iris scheme matching AGENTS.md §9 & gen_readme_banners.py.
const dark = {
  primary: '#EE7798', onPrimary: '#3F0E22', primaryContainer: '#3A1B29', onPrimaryContainer: '#F7C6D4',
  secondary: '#E0B8F0', onSecondary: '#2A1233', secondaryContainer: '#262030', onSecondaryContainer: '#E5BEF7',
  tertiary: '#E8B89A', onTertiary: '#3C2010', tertiaryContainer: '#38251C', onTertiaryContainer: '#F5D5C0',
  info: '#A8C4F5', onInfo: '#171B30', infoContainer: '#1F2538', onInfoContainer: '#B4CBF7',
  error: '#F59AA8', onError: '#44111B', errorContainer: '#401922', onErrorContainer: '#FCC8D0',
  success: '#6DD58C', successContainer: '#133422', onSuccessContainer: '#B9F0C9',
  warning: '#F2BF68', warningContainer: '#382A14', onWarningContainer: '#FCE0A8',
  surface: '#121116', onSurface: '#ECEEF5', onSurfaceVariant: '#B2B4C2',
  surfaceContainerLowest: '#0E0D12', surfaceContainerLow: '#16171F', surfaceContainer: '#18161C',
  surfaceContainerHigh: '#252630', surfaceContainerHighest: '#2F303C',
  outline: '#6E7082', outlineVariant: 'rgba(255, 255, 255, 0.08)',
  inverseSurface: '#ECEEF5', inverseOnSurface: '#18161C', inversePrimary: '#B83B64',
  heroBg: '#18161C', heroAmbient: '#231920', heroAccent: '#EE7798', heroInk: '#3F0E22',
  decodeBg: '#17161E', decodeAmbient: '#201A26', decodeAccent: '#E0B8F0', decodeInk: '#2A1233',
  prefillBg: '#16171F', prefillAmbient: '#191D28', prefillAccent: '#A8C4F5', prefillInk: '#171B30',
  neutralBg: '#16171F', neutralAmbient: '#1C1C23', neutralAccent: 'rgba(255, 255, 255, 0.16)',
  monolithHero: '#EE7798', monolithHeroInk: '#3F0E22',
  monolithDecode: '#E0B8F0', monolithDecodeInk: '#2A1233',
  monolithPrefill: '#A8C4F5', monolithPrefillInk: '#171B30',
  monolithStopped: '#1F1D24', monolithStoppedInk: '#ECEEF5',
  monolithFailed: '#F59AA8', monolithFailedInk: '#44111B',
  chart1: '#E0B8F0', chart2: '#79B8FF', chart3: '#EE7798', chart4: '#6DD58C',
  chart5: '#F2BF68', chart6: '#5ED4D4', chart7: '#F08A6C', chart8: '#B6C2FF',
};

const scheme = (c) => ({
  palette: {
    md: c,
    primary: { main: c.primary, contrastText: c.onPrimary },
    secondary: { main: c.secondary, contrastText: c.onSecondary },
    info: { main: c.info, contrastText: c.onInfo },
    error: { main: c.error, contrastText: c.onError },
    success: { main: c.success },
    warning: { main: c.warning },
    background: { default: c.surface, paper: c.surfaceContainerLow },
    text: { primary: c.onSurface, secondary: c.onSurfaceVariant },
    divider: c.outlineVariant,
    action: { active: c.onSurfaceVariant },
  },
});

export const mono = 'ui-monospace, "SF Mono", "Cascadia Mono", "DejaVu Sans Mono", Menlo, Consolas, monospace';
export const ease = 'cubic-bezier(.2, 0, 0, 1)';
export const mix = (color, percent) => `color-mix(in srgb, ${color} ${percent}%, transparent)`;
export const brandGradient = 'linear-gradient(180deg, #ee7798 0%, #e0b8f0 58%, #a8c4f5 100%)';

/**
 * Ambient surface + 1 px horizontal gradient hairline matching gen_readme_banners.py.
 * Adapts automatically between dark and light schemes via CSS variables.
 * role: 'hero' | 'decode' | 'prefill' | 'neutral'
 */
export const cardSurface = (role = 'neutral') => (theme) => {
  const c = theme.vars.palette.md;
  const map = {
    hero: [c.heroAmbient, c.heroBg, c.heroAccent],
    decode: [c.decodeAmbient, c.decodeBg, c.decodeAccent],
    prefill: [c.prefillAmbient, c.prefillBg, c.prefillAccent],
    neutral: [c.neutralAmbient, c.neutralBg, c.neutralAccent],
  };
  const [l, r, accent] = map[role] ?? map.neutral;
  const isNeutral = role === 'neutral';
  return {
    background: `linear-gradient(90deg, ${l} 0%, ${r} 65%, ${r} 100%) padding-box,
                 linear-gradient(90deg, ${mix(accent, isNeutral ? 22 : 28)} 0%,
                                        ${mix(accent, isNeutral ? 10 : 10)} 45%,
                                        ${c.outlineVariant} 100%) border-box`,
    border: '1px solid transparent',
    '@media (forced-colors: active)': {
      background: 'Canvas',
      borderColor: 'CanvasText',
    },
  };
};

// M3 type scale: size / line height / weight / tracking, in px.
const type = (size, line, weight = 400, tracking = 0) => ({
  fontSize: `${size / 16}rem`,
  lineHeight: `${line / 16}rem`,
  fontWeight: weight,
  letterSpacing: `${tracking / 16}rem`,
});

const md = (theme) => theme.vars.palette.md;

const disabledFill = (theme) => ({
  backgroundColor: mix(md(theme).onSurface, 12),
  color: mix(md(theme).onSurface, 38),
});

export default createTheme({
  motion: { reducedMotion: 'system' },
  cssVariables: { colorSchemeSelector: 'data' },
  colorSchemes: { light: scheme(light), dark: scheme(dark) },
  shape: { borderRadius: 4 },
  typography: {
    fontFamily: '"Google Sans", system-ui, sans-serif',
    h1: type(36, 44, 600, -0.5), // hero display
    h2: type(28, 36, 600, -0.25),
    h3: type(24, 32, 500),
    h4: type(22, 30, 500),
    h5: type(20, 26, 500),
    h6: type(16, 24, 600, 0.15),
    subtitle1: type(16, 24, 500, 0.1),
    subtitle2: type(14, 20, 600, 0.1),
    body1: type(16, 24, 400, 0.15),
    body2: type(14, 20, 400, 0.2),
    button: { ...type(14, 20, 500, 0.1), textTransform: 'none' },
    caption: type(12, 16, 400, 0.35),
    overline: { ...type(12, 16, 500, 0.4), textTransform: 'none' },
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: (theme) => ({
        ':root': {
          colorScheme: 'light dark',
          accentColor: md(theme).primary,
        },
        body: {
          ...theme.typography.body2,
          backgroundColor: md(theme).surface,
          color: md(theme).onSurface,
          scrollbarColor: `${mix(md(theme).onSurfaceVariant, 35)} transparent`,
          textUnderlineOffset: '0.2em',
        },
        [theme.breakpoints.down('sm')]: {
          html: { scrollPaddingBottom: 'calc(88px + env(safe-area-inset-bottom))' },
        },
        '::selection': { backgroundColor: md(theme).primaryContainer, color: md(theme).onPrimaryContainer },
        'input, textarea': { caretColor: md(theme).primary },
        'h1, h2, h3': { textWrap: 'balance' },
      }),
    },

    // State layers (hover 8%, focus / pressed 10%) and crisp focus ring.
    MuiButtonBase: {
      styleOverrides: {
        root: ({ theme }) => ({
          '&::after': {
            content: '""',
            position: 'absolute',
            inset: 0,
            borderRadius: 'inherit',
            backgroundColor: 'currentColor',
            opacity: 0,
            pointerEvents: 'none',
            transition: 'opacity 150ms',
          },
          '@media (hover: hover)': { '&:hover::after': { opacity: 0.08 } },
          '&:active::after, &.Mui-focusVisible::after': { opacity: 0.1 },
          '&.Mui-focusVisible': { outline: `2px solid ${md(theme).primary}`, outlineOffset: 2 },
        }),
      },
    },

    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: {
        root: ({ theme }) => ({
          height: 40,
          minWidth: 0,
          padding: '0 20px',
          borderRadius: 12,
          whiteSpace: 'nowrap',
          transition: 'background-color 150ms, border-color 150ms, color 150ms',
          '@media (prefers-reduced-motion: no-preference)': {
            transition: `border-radius 200ms ${ease}, background-color 150ms, border-color 150ms, color 150ms`,
            '&:active': { borderRadius: 8 },
          },
          '&.Mui-disabled': { color: mix(md(theme).onSurface, 38) },
          variants: [
            {
              props: { size: 'small' },
              style: {
                height: 32,
                padding: '0 14px',
                borderRadius: 10,
                '@media (prefers-reduced-motion: no-preference)': { '&:active': { borderRadius: 6 } },
              },
            },
            {
              props: { size: 'large' },
              style: {
                ...theme.typography.subtitle1,
                fontWeight: 600,
                height: 52,
                padding: '0 26px',
                borderRadius: 14,
                '@media (prefers-reduced-motion: no-preference)': { '&:active': { borderRadius: 10 } },
              },
            },
            ...['primary', 'error', 'secondary', 'info'].map((color) => ({
              props: { variant: 'contained', color },
              style: {
                backgroundColor: theme.vars.palette[color].main,
                color: theme.vars.palette[color].contrastText,
                willChange: 'transform',
                transform: 'translateZ(0)',
                '&:hover': { backgroundColor: theme.vars.palette[color].main },
                '&.Mui-disabled': disabledFill(theme),
              },
            })),
            {
              props: { variant: 'tonal' },
              style: {
                backgroundColor: md(theme).surfaceContainerHigh,
                color: md(theme).onSurface,
                border: `1px solid ${md(theme).outlineVariant}`,
                '&:hover': { backgroundColor: md(theme).surfaceContainerHighest },
                '&.Mui-disabled': { ...disabledFill(theme), borderColor: 'transparent' },
              },
            },
            {
              props: { variant: 'outlined' },
              style: {
                border: `1px solid ${md(theme).outline}`,
                color: 'inherit',
                '&:hover': { border: `1px solid ${md(theme).outline}`, backgroundColor: 'transparent' },
                '&.Mui-disabled': { border: `1px solid ${mix(md(theme).onSurface, 12)}` },
              },
            },
            {
              props: { variant: 'text' },
              style: { padding: '0 12px', '&:hover': { backgroundColor: 'transparent' } },
            },
          ],
        }),
        startIcon: { marginLeft: -4, marginRight: 8 },
      },
    },

    MuiIconButton: {
      styleOverrides: {
        root: ({ theme }) => ({
          width: 40,
          height: 40,
          transition: 'color 150ms',
          '@media (prefers-reduced-motion: no-preference)': {
            transition: `border-radius 200ms ${ease}, color 150ms`,
            '&:active': { borderRadius: 12 },
          },
          '&:hover': { backgroundColor: 'transparent' },
          '&.Mui-disabled': { color: mix(md(theme).onSurface, 38) },
          variants: [{ props: { size: 'small' }, style: { width: 32, height: 32 } }],
        }),
      },
    },

    MuiSwitch: {
      defaultProps: {
        disableRipple: true,
        icon: <span className="thumb" />,
        checkedIcon: (
          <span className="thumb">
            <CheckRounded />
          </span>
        ),
      },
      styleOverrides: {
        root: {
          width: 52,
          height: 32,
          padding: 0,
          overflow: 'visible',
          flexShrink: 0,
          variants: [
            {
              props: { size: 'small' },
              style: {
                width: 38,
                height: 22,
                '& .MuiSwitch-switchBase': {
                  width: 22,
                  height: 22,
                  '& .MuiSwitch-input': { left: 0, width: 38 },
                  '& .thumb': { width: 12, height: 12 },
                  '&:active .thumb': { width: 16, height: 16 },
                  '&.Mui-checked': {
                    transform: 'translateX(16px)',
                    '& .MuiSwitch-input': { left: -16 },
                    '& .thumb': { width: 16, height: 16 },
                    '&:active .thumb': { width: 18, height: 18 },
                    '& svg': { fontSize: 12 },
                  },
                },
                '& .MuiSwitch-track': { width: 38, height: 22, borderRadius: 11 },
              },
            },
          ],
        },
        switchBase: ({ theme }) => ({
          width: 32,
          height: 32,
          padding: 0,
          top: 0,
          left: 0,
          color: md(theme).outline,
          '&::after': { inset: -4, borderRadius: '50%' },
          '&:hover': { backgroundColor: 'transparent' },
          '& .MuiSwitch-input': { left: 0, width: 52 },
          '& .thumb': {
            width: 16,
            height: 16,
            borderRadius: '50%',
            backgroundColor: 'currentColor',
            display: 'grid',
            placeItems: 'center',
            '@media (prefers-reduced-motion: no-preference)': {
              transition: `width 150ms ${ease}, height 150ms ${ease}`,
            },
          },
          '&:active .thumb': { width: 26, height: 26 },
          '&.Mui-checked': {
            transform: 'translateX(20px)',
            color: md(theme).primary,
            '&:hover': { backgroundColor: 'transparent' },
            '& .MuiSwitch-input': { left: -20 },
            '& .thumb': { width: 24, height: 24, backgroundColor: md(theme).onPrimary },
            '&:active .thumb': { width: 26, height: 26 },
            '& svg': { fontSize: 16, color: md(theme).primary },
          },
          '&.Mui-checked + .MuiSwitch-track': {
            backgroundColor: md(theme).primary,
            borderColor: md(theme).primary,
            opacity: 1,
          },
          '&.Mui-disabled': { opacity: 0.38 },
          '&.Mui-disabled + .MuiSwitch-track': { opacity: 0.38 },
        }),
        track: ({ theme }) => ({
          boxSizing: 'border-box',
          width: 52,
          height: 32,
          borderRadius: 16,
          border: `2px solid ${md(theme).outline}`,
          backgroundColor: md(theme).surfaceContainerHighest,
          opacity: 1,
        }),
      },
    },

    MuiToggleButtonGroup: {
      styleOverrides: {
        root: ({ theme }) => ({
          padding: 3,
          gap: 2,
          borderRadius: 12,
          backgroundColor: md(theme).surfaceContainerLowest,
          border: `1px solid ${md(theme).outlineVariant}`,
          '& .MuiToggleButton-root.MuiToggleButtonGroup-grouped': {
            margin: 0,
            border: 0,
            borderRadius: 9,
          },
        }),
      },
    },
    MuiToggleButton: {
      defaultProps: { disableRipple: true },
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.button,
          height: 36,
          padding: '0 14px',
          gap: 8,
          border: 0,
          borderRadius: 9,
          color: md(theme).onSurfaceVariant,
          ...theme.applyStyles('dark', { color: '#7e7e8c' }),
          backgroundColor: 'transparent',
          transition: 'background-color 120ms, color 120ms',
          '&:hover': { backgroundColor: mix(md(theme).onSurface, 6) },
          '&.Mui-focusVisible': { outline: `2px solid ${md(theme).primary}`, outlineOffset: -2 },
          '&.Mui-selected, &.Mui-selected:hover': {
            backgroundColor: md(theme).primaryContainer,
            color: md(theme).onPrimaryContainer,
            fontWeight: 600,
            boxShadow: `inset 0 0 0 1px ${mix(md(theme).primary, 25)}`,
            '@media (forced-colors: active)': { forcedColorAdjust: 'none', backgroundColor: 'Highlight', color: 'HighlightText' },
          },
        }),
      },
    },

    MuiChip: {
      styleOverrides: {
        root: {
          borderRadius: 10,
          fontWeight: 500,
        },
        outlined: ({ theme }) => ({
          borderColor: md(theme).outlineVariant,
        }),
      },
    },

    MuiTextField: { defaultProps: { size: 'small' } },
    MuiInputBase: {
      styleOverrides: {
        input: ({ theme }) => ({
          '&::placeholder': { color: md(theme).onSurfaceVariant, opacity: 0.85 },
        }),
      },
    },
    MuiOutlinedInput: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 10,
          backgroundColor: mix(md(theme).surfaceContainerLowest, 50),
          '& .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).outlineVariant },
          '& .MuiOutlinedInput-notchedOutline legend': { fontSize: '0.75rem', fontWeight: 500, letterSpacing: '0.15px' },
          '&:hover .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).outline },
          '&.Mui-focused .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).primary, borderWidth: 2 },
          '&.Mui-error .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).error },
        }),
      },
    },
    MuiInputLabel: {
      styleOverrides: { root: ({ theme }) => ({ color: md(theme).onSurfaceVariant, fontWeight: 500 }) },
    },
    MuiFormHelperText: {
      styleOverrides: { root: ({ theme }) => ({ ...theme.typography.caption, margin: '4px 12px 0' }) },
    },

    MuiPaper: {
      defaultProps: { elevation: 0 },
      styleOverrides: { root: { backgroundImage: 'none' } },
    },
    MuiMenu: {
      defaultProps: { transitionDuration: { enter: 160, exit: 100 } },
      styleOverrides: {
        paper: ({ theme }) => ({
          marginTop: 4,
          borderRadius: 14,
          backgroundColor: md(theme).surfaceContainerHigh,
          border: `1px solid ${md(theme).outlineVariant}`,
          boxShadow: '0 8px 24px rgb(0 0 0 / .28)',
        }),
        list: { padding: 4 },
      },
    },
    MuiMenuItem: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          minHeight: 42,
          borderRadius: 10,
          whiteSpace: 'normal',
          overflowWrap: 'anywhere',
          '&:hover, &.Mui-focusVisible': { backgroundColor: 'transparent' },
          '&.Mui-focusVisible': { outlineOffset: -3 },
          '&.Mui-selected, &.Mui-selected:hover, &.Mui-selected.Mui-focusVisible': {
            backgroundColor: md(theme).primaryContainer,
            color: md(theme).onPrimaryContainer,
          },
        }),
      },
    },

    MuiDialog: {
      styleOverrides: {
        paper: ({ theme }) => ({
          margin: 24,
          borderRadius: 24,
          backgroundColor: md(theme).surfaceContainerHigh,
          border: `1px solid ${md(theme).outlineVariant}`,
          boxShadow: '0 16px 40px rgb(0 0 0 / .35)',
          '@media (max-height: 440px)': {
            marginBlock: 8,
            maxHeight: 'calc(100% - 16px)',
            '& .MuiDialogTitle-root, & .MuiDialogActions-root': { paddingBlock: 8 },
          },
        }),
      },
    },
    MuiDialogTitle: {
      styleOverrides: {
        root: ({ theme }) => ({ ...theme.typography.h4, padding: '24px 24px 16px', overflowWrap: 'anywhere' }),
      },
    },
    MuiDialogContent: {
      styleOverrides: { root: ({ theme }) => ({ padding: '0 24px', color: md(theme).onSurfaceVariant, overflowWrap: 'anywhere' }) },
    },
    MuiDialogActions: {
      styleOverrides: {
        root: { padding: '12px 24px 18px', gap: 8, '& > :not(style) ~ :not(style)': { margin: 0 } },
      },
    },

    MuiTooltip: {
      defaultProps: { enterDelay: 350 },
      styleOverrides: {
        tooltip: ({ theme }) => ({
          ...theme.typography.caption,
          borderRadius: 8,
          padding: '6px 10px',
          backgroundColor: md(theme).surfaceContainerHighest,
          color: md(theme).onSurface,
          border: `1px solid ${md(theme).outlineVariant}`,
          boxShadow: '0 6px 18px rgb(0 0 0 / .28)',
          overflowWrap: 'anywhere',
        }),
      },
    },

    MuiSnackbarContent: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 14,
          backgroundColor: md(theme).inverseSurface,
          color: md(theme).inverseOnSurface,
          flexWrap: 'nowrap',
          maxWidth: '100%',
          '& .MuiSnackbarContent-message': { minWidth: 0, overflowWrap: 'anywhere', maxHeight: '40dvh', overflowY: 'auto' },
          '& .MuiButtonBase-root': { color: md(theme).inversePrimary },
        }),
      },
    },

    MuiAlert: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 14,
          alignItems: 'center',
          overflowWrap: 'anywhere',
          border: `1px solid ${md(theme).outlineVariant}`,
          variants: [
            ['error', 'errorContainer', 'onErrorContainer'],
            ['warning', 'warningContainer', 'onWarningContainer'],
            ['info', 'infoContainer', 'onInfoContainer'],
            ['success', 'successContainer', 'onSuccessContainer'],
          ].map(([severity, background, color]) => ({
            props: { severity },
            style: {
              backgroundColor: md(theme)[background],
              color: md(theme)[color],
              '& .MuiAlert-icon': { color: 'inherit' },
            },
          })),
        }),
      },
    },

    MuiLinearProgress: {
      styleOverrides: {
        root: ({ theme }) => ({
          height: 6,
          borderRadius: 3,
          backgroundColor: md(theme).surfaceContainerHighest,
        }),
        bar: ({ theme }) => ({
          borderRadius: 3,
          backgroundColor: md(theme).info,
        }),
      },
    },

    MuiStepIcon: {
      styleOverrides: {
        root: ({ theme }) => ({
          color: md(theme).surfaceContainerHighest,
          '&.Mui-active': { color: md(theme).primary },
          '&.Mui-completed': { color: md(theme).info },
          '& .MuiStepIcon-text': { fill: md(theme).onSurfaceVariant, fontWeight: 600 },
          '&.Mui-active .MuiStepIcon-text': { fill: md(theme).onPrimary },
          '&.Mui-completed .MuiStepIcon-text': { fill: md(theme).onInfo },
        }),
      },
    },

    MuiTableCell: {
      styleOverrides: {
        root: ({ theme }) => ({ borderBottomColor: md(theme).outlineVariant, padding: '8px 16px' }),
        head: ({ theme }) => ({ ...theme.typography.overline, color: md(theme).onSurfaceVariant }),
      },
    },

    MuiAutocomplete: {
      styleOverrides: {
        paper: ({ theme }) => ({
          marginTop: 4,
          borderRadius: 14,
          backgroundColor: md(theme).surfaceContainerHigh,
          border: `1px solid ${md(theme).outlineVariant}`,
          boxShadow: '0 8px 24px rgb(0 0 0 / .28)',
        }),
        groupLabel: ({ theme }) => ({
          ...theme.typography.overline,
          lineHeight: '2rem',
          backgroundColor: md(theme).surfaceContainerHigh,
          color: md(theme).primary,
        }),
        option: { borderRadius: 8, marginInline: 4, overflowWrap: 'anywhere' },
        groupUl: { '& .MuiAutocomplete-option': { paddingLeft: 12 } },
      },
    },

    MuiChartsTooltip: {
      styleOverrides: {
        paper: ({ theme }) => ({
          borderRadius: 12,
          border: `1px solid ${md(theme).outlineVariant}`,
          backgroundColor: md(theme).surfaceContainerHighest,
          boxShadow: '0 6px 20px rgb(0 0 0 / .3)',
        }),
      },
    },

    MuiSkeleton: {
      styleOverrides: {
        root: ({ theme }) => ({ backgroundColor: md(theme).monolithStopped }),
        rounded: { borderRadius: 20 },
      },
    },
  },
});

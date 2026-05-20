import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        brand: {
          50:  '#fdf4ff',
          100: '#fae8ff',
          200: '#f3d0fe',
          300: '#e9a8fd',
          400: '#d873fa',
          500: '#c144f3',
          600: '#a721d9',
          700: '#8b18b4',
          800: '#721893',
          900: '#5e1778',
          950: '#3d0551',
        },
        glow: {
          50:  '#fff7ed',
          100: '#ffedd5',
          200: '#fed7aa',
          300: '#fdba74',
          400: '#fb923c',
          500: '#f97316',
          600: '#ea580c',
          700: '#c2410c',
          800: '#9a3412',
          900: '#7c2d12',
        },
        surface: {
          DEFAULT: '#0f0a1e',
          card:    '#1a1030',
          elevated:'#221642',
          border:  '#2d1f50',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        display: ['Outfit', 'Inter', 'sans-serif'],
      },
      backgroundImage: {
        'gradient-radial': 'radial-gradient(var(--tw-gradient-stops))',
        'glow-gradient': 'linear-gradient(135deg, #c144f3 0%, #f97316 100%)',
        'hero-mesh': 'radial-gradient(ellipse at 20% 50%, rgba(193,68,243,0.15) 0%, transparent 50%), radial-gradient(ellipse at 80% 20%, rgba(249,115,22,0.12) 0%, transparent 50%)',
      },
      animation: {
        'float': 'float 6s ease-in-out infinite',
        'pulse-glow': 'pulseGlow 2s ease-in-out infinite',
        'slide-up': 'slideUp 0.4s ease-out',
        'fade-in': 'fadeIn 0.3s ease-out',
        'scan-line': 'scanLine 2s linear infinite',
        'spin-slow': 'spin 8s linear infinite',
      },
      keyframes: {
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-10px)' },
        },
        pulseGlow: {
          '0%, 100%': { boxShadow: '0 0 20px rgba(193,68,243,0.3)' },
          '50%': { boxShadow: '0 0 40px rgba(193,68,243,0.6)' },
        },
        slideUp: {
          from: { opacity: '0', transform: 'translateY(16px)' },
          to: { opacity: '1', transform: 'translateY(0)' },
        },
        fadeIn: {
          from: { opacity: '0' },
          to: { opacity: '1' },
        },
        scanLine: {
          '0%': { top: '0%' },
          '100%': { top: '100%' },
        },
      },
      boxShadow: {
        'glow-sm': '0 0 12px rgba(193,68,243,0.25)',
        'glow-md': '0 0 24px rgba(193,68,243,0.35)',
        'glow-lg': '0 0 48px rgba(193,68,243,0.4)',
        'glow-orange': '0 0 24px rgba(249,115,22,0.35)',
        'card': '0 4px 24px rgba(0,0,0,0.4)',
      },
    },
  },
  plugins: [],
}

export default config

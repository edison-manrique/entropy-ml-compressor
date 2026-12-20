import { render } from '@solidjs/web';
import './styles/global.css';
import App from './App.tsx';

const root = document.getElementById('root');
if (!root) {
  throw new Error('Root mount element #root not found.');
}

render(() => <App />, root);

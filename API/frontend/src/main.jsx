import React from 'react';
import ReactDOM from 'react-dom/client';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Login from './components/Login.jsx';
import Profile from './components/Profile.jsx';
import Dashboard from './components/Dashboard.jsx';
import Ephemeroptera from './components/Ephemeroptera.jsx';
import UserForm from './components/UserForm.jsx';
import PrivateRoute from './components/privateRoutes.jsx';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Login />} />
        <Route path="/profile/:id" element={<Profile />} />
        <Route path="/dashboard" element={
          <PrivateRoute>
            <Dashboard />
          </PrivateRoute>
        } />
        <Route path="/Ephemeroptera/" element={<Ephemeroptera />} />
        <Route path="/UserForm" element={<UserForm />} />
      </Routes>
    </BrowserRouter>
  </React.StrictMode>
);

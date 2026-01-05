import axios from "axios";
import React, {act, useState} from "react";
import '../styles/UserForm.css';
import { useNavigate } from "react-router-dom";
/*
"nombre": "Usuario nuevo",
        "correo": "test@test1.com",
        "password": "123456",
        "institution": "Un Super Usuario",
        "address": "Nowhere man 3",
        "activo": true,
        "roles": "superAdminRole",
        "nickname": "SUDO1"

*/ 
export default function UserForm({ onSubmit }) {
    const [username, setUsername] = useState("");
    const [email, setEmail] = useState("");
    const [password, setPassword] = useState("");
    const [institution, setInstitution] = useState("");
    const [address, setAddress] = useState("");
    const [nickname, setNickname] = useState("");
    const navigate = useNavigate();
    
    const handleSubmit = async (e) => {
        e.preventDefault();

    try{
        const userData = {
            nombre: username,
            correo: email,
            password: password,
            institution: institution,
            address: address,
            activo: false,
            roles: 'normalUser',
            nickname: nickname
        }
    console.log("Datos del usuario a crear:", userData);
    const response = await axios.post("http://localhost:8080/api/createANewUser", userData)
        console.log("Usuario creado:", response);
        alert("Usuario creado exitosamente");
    if(!response.data.result.success){
        const resetForm = () => {
            setUsername("");
            setEmail("");
            setPassword("");
            setInstitution("");
            setAddress("");
            setNickname("");
            setRoles("userRole");
        }
        resetForm();
    }else{
        
        navigate('/dashboard');
    }


    }
    catch (error) {
        console.error("Error al crear el usuario:", error);
        

    } 
    }
    return (
        <div className="user-form-container">
        <h2>
            Para crear un nuevo usuario, por favor complete el siguiente formulario:</h2>
            <br />
            <h5>
            <em>Los nuevos usuarios sólo tienen permisos de usuario normal.</em>
            <br />
            <em>Un administrador deberá activar su cuenta posteriormente.</em>
            </h5>
        
        <form onSubmit={handleSubmit}>
            <input style={{marginBottom: '10px'}}
                type="text"
                placeholder="Nombre de usuario"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                required
            />
            <input
                type="email"
                placeholder="Correo electrónico"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
            />  
            <input
                type="password"
                placeholder="Contraseña"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
            />
            <input
                type="text"
                placeholder="Institución"
                value={institution}
                onChange={(e) => setInstitution(e.target.value)}
                required
            />
            <input
                type="text"
                placeholder="Dirección"
                value={address}
                onChange={(e) => setAddress(e.target.value)}
                required
            />
            <input
                type="text"
                placeholder="Nickname"
                value={nickname}
                onChange={(e) => setNickname(e.target.value)}
                required
            />
            <button type="submit">Crear Usuario</button>
        </form>
        </div>
        
    );
}

